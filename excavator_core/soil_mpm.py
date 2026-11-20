"""MPM 흙의 순수 numpy 쪽: 버킷 기하, Mohr-Coulomb 재료, 입자 더미, 판정 지표.

GPU 솔버(`soil_mpm/solver.py`, NVIDIA Warp)가 이 모듈의 수식을 그대로 커널로 옮긴다. 여기 numpy
구현은 (1) Isaac·Warp 없이 테스트하는 기준(reference)이고 (2) 실기·분석 스크립트가 같은 판정
(버킷 안 / 드롭존 안 / 표면 높이)을 쓰게 하는 공용 코드다.

출처 — Kumar lab (UT Austin, Geoelements / CB-Geo):
  * 재료: CB-Geo MPM `include/materials/mohr_coulomb.tcc` 의 Mohr-Coulomb (마찰각 φ, 팽창각 ψ,
    점착력 c, 인장 차단 σ_t, 비연합 유동). CB-Geo 는 불변량(ε, ρ, θ) 공간에서 한 번에 되돌리고
    소성 포텐셜을 Menetrey-Willam 로 매끄럽게 만든다. 여기선 같은 항복면을 **주응력 공간의 정확한
    다면 되돌림**(평면 → 모서리 → 꼭짓점, Clausen et al. 2006)으로 푼다. 실시간 GPU 에서 꼭짓점
    (무점착 모래의 인장 상태)이 반복 없이 안정적으로 풀리기 때문이다.
  * 버킷 접촉: CB-Geo `contacts/contact_friction` (Bardenhagen 2001 다물체 Coulomb 마찰 접촉)을
    강체 버킷에 맞게 줄인 형태. 절점에서 상대속도의 법선 성분이 파고들면 지우고, 접선 성분을
    μ|Δv_n| 만큼 줄인다. 흙 운동량 변화의 반대가 버킷에 걸리는 힘이다.
  * 시간적분: LearnMPM/diffmpm 의 USL 순서(P2G → 절점 갱신 → G2P → 응력 갱신)를 MLS-MPM
    (2차 B-spline, APIC; Hu et al. 2018)으로 바꿨다. 선형 형상함수의 셀 경계 잡음을 피하려는 것.

부호: 응력은 **인장 +**. 좌표는 env 원점 기준 world (z 위).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from . import interface as I
from . import kinematics as K

# ── 버킷 기하 ──────────────────────────────────────────────────────────────────
# [USD] assets/excavator/excavator.usd 의 bucket/collisions 여섯 Cube 를 bucket 프레임으로 읽은 값
# (center, rpy, size). sim 에서는 `sim_isaac/soil_mpm_scene.read_bucket_panels` 가 USD 와 1 mm 로
# 대조한다. 0 뒷판, 1~3 바닥(뒤→날), 4·5 옆판(±16.7° 기울어 안쪽이 좁아진다).
BUCKET_PANELS = (
    ((1.000, 0.000, -0.250), (0.000, 0.000, 0.000), (0.20, 1.90, 0.500)),
    ((0.933, 0.000, -0.750), (0.000, 1.833, 0.000), (0.58, 1.90, 0.200)),
    ((0.683, 0.000, -1.183), (0.000, 2.356, 0.000), (0.58, 1.90, 0.200)),
    ((0.250, 0.000, -1.433), (0.000, 2.880, 0.000), (0.58, 1.90, 0.200)),
    ((0.450, 0.869, -0.707), (-2.851, 0.000, 0.000), (0.90, 0.30, 1.566)),
    ((0.450, -0.869, -0.707), (-0.291, 0.000, 0.000), (0.90, 0.30, 1.566)),
)
# [USD/SIM] 옆에서 본 버킷 안쪽 윤곽 (bucket x, z). 첫 점 = 윗판 뒤끝, 끝 점 = 절삭날(tip).
# 보이는 버킷(visuals/bucket_scoop)은 윗판(z = 0, x 0~1)·뒤판·바닥·옆판이 막혀 있고 **입구는 앞(x = 0 면)**이다.
BUCKET_PROFILE = np.array([[0.90, 0.00], [0.90, -0.50], [0.78, -0.95], [0.45, -1.27], [0.00, -1.40]])


def euler_rotation(rpy) -> np.ndarray:
    """USD xformOp:rotateXYZ 와 같은 순서 R = Rz·Ry·Rx (rad)."""
    x, y, z = rpy
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1., 0, 0], [0, cx, -sx], [0, sx, cx]]))


def _bucket_mpm_panels(panels=BUCKET_PANELS, inset: float = I.MPM_BUCKET_WALL_INSET_M):
    """흙(MPM)이 보는 버킷 = USD 콜라이더 여섯 장 중 옆판을 안으로 inset 민 것 + 보이는 윗판 (I.MPM_BUCKET_WALL_INSET_M)."""
    out = list(panels[:4])
    for center, rpy, size in panels[4:6]:                       # 옆판: 두께 방향(가장 얇은 축)으로 안쪽(|y| 줄어드는 쪽)
        R = euler_rotation(rpy)
        axis = R[:, int(np.argmin(size))]
        inward = axis if axis[1] * center[1] < 0 else -axis
        out.append((tuple(np.asarray(center) + inset * inward), rpy, size))
    # 윗판: 아래면이 보이는 윗판(z = 0)보다 inset 아래, 앞(입구 x = 0)부터 뒤판 바깥면(x = 1.1)까지, 옆판 위끝과 겹치게
    out.append(((0.55, 0.0, 0.1 - inset), (0.0, 0.0, 0.0), (1.10, 1.50, 0.20)))
    return tuple(out)


BUCKET_MPM_PANELS = _bucket_mpm_panels()


def panel_arrays(panels=BUCKET_PANELS):
    """(centers [6,3], rotations [6,3,3] (열 = 패널 축, bucket 프레임), half sizes [6,3])."""
    centers = np.array([p[0] for p in panels], float)
    rots = np.stack([euler_rotation(p[1]) for p in panels])
    half = np.array([p[2] for p in panels], float) / 2
    return centers, rots, half


def bucket_pose_fk(q, geom: K.ArmGeometry = K.GEOM_V1):
    """관절각 (boom, stick, bucket, cab) → 버킷 링크 (pivot world [3], R world←bucket [3,3])."""
    q = np.asarray(q, float).ravel()
    pivot = K.arm_joint_positions(q, geom)[3]
    return pivot, geom.base_rot @ euler_rotation((0., float(q[:3].sum()), float(q[3])))


ARM_LINKS = ('base_link', 'cab', 'boom', 'stick', 'bucket')   # 흙과 닿는 링크 (USD 이름) — 이 순서가 body 번호
BUCKET_BODY = ARM_LINKS.index('bucket')


def link_poses_fk(q, geom: K.ArmGeometry = K.GEOM_V1):
    """관절각 → ARM_LINKS 각 링크 원점 world 위치 [5,3] 와 회전 [5,3,3]. base 자세 = geom (free base 면 실측)."""
    q = np.asarray(q, float).ravel()
    j = K.arm_joint_positions(q, geom)
    b, s_, k, c = q
    rb = geom.base_rot
    P = np.array([geom.base_xyz, j[0], j[1], j[2], j[3]], float)
    R = np.stack([rb] + [rb @ euler_rotation((0., a, float(c))) for a in (0., b, b + s_, b + s_ + k)])
    return P, R


def quat_xyzw_to_matrix(quat) -> np.ndarray:
    """PhysX tensor / Isaac Lab 3 의 (x, y, z, w) 쿼터니언 → 회전행렬."""
    x, y, z, w = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotation_log(R) -> np.ndarray:
    """회전행렬 → 회전벡터 (축·각, rad)."""
    c = np.clip((np.trace(R) - 1) / 2, -1., 1.)
    angle = math.acos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-8:
        return w / 2
    if math.pi - angle < 1e-6:          # 180° 근처: 대각에서 축을 읽는다
        axis = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        k = int(np.argmax(axis))
        axis[np.arange(3) != k] = np.sign(R[k, np.arange(3) != k] + R[np.arange(3) != k, k]) * axis[np.arange(3) != k]
        return axis / np.linalg.norm(axis) * angle
    return w * angle / (2 * math.sin(angle))


def pose_twist(p0, R0, p1, R1, dt: float):
    """두 자세 사이 일정 twist: 피벗 속도 v [3], 각속도 ω [3] (world).

    솔버는 물리 1 step 동안 버킷을 p(s) = p0 + v s, R(s) = exp(ω s) R0 로 보간해 substep 마다
    경계를 움직인다. 버킷 표면 점 x 의 속도는 v + ω × (x − p(s)).
    """
    return (np.asarray(p1, float) - p0) / dt, rotation_log(np.asarray(R1) @ np.asarray(R0).T) / dt


def soil_joint_torques(q, point, force, torque, geom: K.ArmGeometry = K.GEOM_V1, link: str = 'bucket') -> np.ndarray:
    """링크 하나에 걸린 흙 wrench (point 에 force, 그 점 기준 torque) → 관절 일반화 힘 [boom, stick, bucket, cab]
    (N·m). 그 링크를 움직이는 관절만 받는다(붐에 걸린 힘은 스틱·버킷 관절과 무관). 부호: 양수 = 그 관절각을
    늘리는 쪽. 붐·스틱·버킷 축 = cab 회전된 y, cab 축 = z."""
    j = K.arm_joint_positions(q, geom)
    point, force, torque = (np.asarray(v, float) for v in (point, force, torque))
    c = float(np.asarray(q, float).ravel()[3])
    y = geom.base_rot @ np.array([-np.sin(c), np.cos(c), 0.])
    axes, origins = (y, y, y, geom.base_rot[:, 2]), (j[1], j[2], j[3], j[0])
    depth = ARM_LINKS.index(link)                                  # base 0, cab 1, boom 2, stick 3, bucket 4
    moves = (depth >= 2, depth >= 3, depth >= 4, depth >= 1)       # boom, stick, bucket, cab 관절
    return np.array([a @ (torque + np.cross(point - o, force)) if m else 0.
                     for a, o, m in zip(axes, origins, moves)])


def arm_soil_joint_torques(q, points, forces, torques, geom: K.ArmGeometry = K.GEOM_V1) -> np.ndarray:
    """ARM_LINKS 순서의 링크별 흙 wrench [5,3] 들 → 관절 일반화 힘 합 [boom, stick, bucket, cab]."""
    return sum(soil_joint_torques(q, p, f, t, geom, link) for link, p, f, t in zip(ARM_LINKS, points, forces, torques))


class TeleopValves:
    """레버(−1/0/+1, 관절별) → 관절 위치 목표. 유압 굴착기처럼:

    - 스풀: 관절 속도가 레버를 시간상수 τ 의 2 차 임계감쇠로 따라간다 (계단 속도는 팔 드라이브를 울린다).
    - 압력-유량: 흙 반력을 거스르는 관절은 속도 × √(1 − |τ_흙|/한계), 한계에서 멈춤.
    - windup: 목표가 실측보다 `lead` 넘게 앞서지 않게, 앞선 만큼 속도를 연속으로 줄인다.
    - 레버를 놓으면 그 순간 목표가 실측보다 앞서 있던 양(갇힌 압력)을 τ 로 풀어 그 자리를 지킨다. 안 풀면 흙을
      릴리프 압력(구동 한계의 90 %)으로 계속 눌러 흙 반력 잡음에 드라이브가 포화돼 4 Hz 로 떨었다(피벗 가속도
      RMS 18 vs 5 m/s²). 목표를 실측으로 점프시키면 MPM 버킷이 한 step 에 4 m/s 로 튀었고, 목표가 실측을 계속
      따라가면 팔이 닻을 잃어 5 Hz 로 붙었다 떨어졌다 했다(11-01).
    - 릴리프: 드라이브 토크(≈ 강성 × (목표 − 실측))가 한계를 넘으면 목표가 넘친 만큼 실측 쪽으로 물러난다
      (기름이 빠져 실린더가 밀린 자리에 남는다). 구동 한계에서 밀려난 팔이 원래 목표로 되돌아와 박히지 않는다.
    상수 설명은 interface.py 의 TELEOP_* 블록.
    """

    def __init__(self, q, rate_max=I.BB_RATE_MAX, dt: float = 1 / I.PHYSICS_HZ, tau: float = I.TELEOP_VALVE_TAU_S,
                 stall_torque=None, lead: float = I.TELEOP_TARGET_LEAD_RAD, lo=I.JLIM_LO, hi=I.JLIM_HI,
                 stiffness: float = I.DRIVE_STIFFNESS, relief_tau: float = I.TELEOP_VALVE_TAU_S):
        self.rate_max = np.asarray(rate_max, float)
        self.dt, self.k = dt, min(1., dt / tau) if tau > 0 else 1.
        # 관절별 정지 토크 [4] (스칼라를 주면 네 관절 공통). 기본 = 관절 토크 한계 × TELEOP_STALL_FRACTION
        self.stall_torque = np.broadcast_to(np.asarray(
            I.TELEOP_STALL_FRACTION * I.arm_max_torque() if stall_torque is None else stall_torque, float),
            np.shape(q)).copy()
        self.lead = lead
        self.relief_dev = self.stall_torque / stiffness       # 드라이브 토크 ≈ 강성 × (목표 − 실측), 관절별 [4]
        self.k_relief = min(1., dt / relief_tau) if relief_tau > 0 else 1.
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.reset(q)

    def reset(self, q):
        self.target = np.asarray(q, float).copy()
        self.spool = np.zeros_like(self.target)     # 1 차 지연 중간값 (rad/s)
        self.rate = np.zeros_like(self.target)      # 스풀이 여는 관절 속도 (rad/s)
        self.stalled = np.zeros(self.target.shape, bool)
        self.unwind = np.zeros_like(self.target)    # 레버를 놓을 때 남은 앞섬 — τ 로 풀어 준다
        self.lever = np.zeros_like(self.target)
        self.intent = np.zeros_like(self.target)
        return self.target.copy()

    def _open_rate(self, lever, q) -> np.ndarray:
        """레버 → 스풀이 여는 관절 속도 (rad/s). 실측 유압 모델을 쓰는 하위 클래스가 바꾼다 (hydraulics.MeasuredValves)."""
        self.spool += self.k * (lever * self.rate_max - self.spool)
        self.rate += self.k * (self.spool - self.rate)
        return self.rate.copy()

    def step(self, lever, q_measured, tau_soil=None) -> np.ndarray:
        lever = np.asarray(lever, float)
        q = np.asarray(q_measured, float)
        tau = np.zeros_like(q) if tau_soil is None else np.asarray(tau_soil, float)
        v = self._open_rate(lever, q)
        self.intent = v.copy()                       # 흙 반력으로 줄이기 전 레버가 여는 관절 속도 (흙 저항 방향용 — soil_height)
        against = v * tau < 0
        v[against] *= np.sqrt(np.clip(1 - np.abs(tau[against]) / self.stall_torque[against], 0., 1.))   # 오리피스 유량 ∝ √ΔP
        self.stalled = against & (np.abs(tau) >= self.stall_torque)
        ahead = (self.target - q) * np.sign(v)                       # 움직이는 쪽으로 앞선 양
        v *= np.clip(1 - ahead / self.lead, 0., 1.)
        # 실린더 끝 쿠션: 관절 한계에 다가가면 거리에 비례해 감속 (한계에서 잘리면 한 step 에 멈춰 MPM 버킷이 튄다)
        cushion = 2 * self.dt / self.k
        v = np.clip(v, -(self.target - self.lo) / cushion, (self.hi - self.target) / cushion)
        released = (lever == 0) & (self.lever != 0)
        self.unwind[released] = (self.target - q)[released]
        self.unwind[lever != 0] = 0.
        self.lever = lever.copy()
        dec = self.k * self.unwind
        self.unwind -= dec
        tgt = self.target - dec + v * self.dt
        dev = tgt - q
        excess = dev - np.clip(dev, -self.relief_dev, self.relief_dev)
        self.target = np.clip(tgt - self.k_relief * excess, self.lo, self.hi)
        return self.target.copy()


class MPMBucketPose:
    """MPM 이 볼 버킷 자세 = FK(q_target + d), d ← 저역통과(q_measured − q_target), 시간상수 τ.

    q_target 은 방금 끝난 물리 step 에 드라이브로 보낸 관절 목표, q_measured 는 그 step 뒤 실측.
    목표 경로는 지연 없이 흙에 닿고, 부하에 의한 처짐만 τ 로 느리게 따라간다 (I.MPM_DEFLECTION_TAU_S 설명).
    여러 env 를 한 번에 다룬다: 입력 [N,4].
    """

    def __init__(self, n: int, geom: K.ArmGeometry = K.GEOM_V1, tau: float = I.MPM_DEFLECTION_TAU_S,
                 dt: float = 1 / I.PHYSICS_HZ):
        self.geom, self.k = geom, min(1., dt / tau) if tau > 0 else 1.
        self.d = np.zeros((n, 4))

    def reset(self, ids=None):
        if ids is None:
            self.d[:] = 0
        else:
            self.d[np.atleast_1d(ids)] = 0

    def __call__(self, q_target, q_measured, links: bool = False):
        """버킷 자세 [N,3]·[N,3,3]. links=True 면 ARM_LINKS 전부 [N,5,3]·[N,5,3,3] (같은 걸러진 관절각의 FK)."""
        q_target = np.atleast_2d(np.asarray(q_target, float))
        self.d += self.k * (np.atleast_2d(q_measured) - q_target - self.d)
        q = q_target + self.d
        poses = [(link_poses_fk if links else bucket_pose_fk)(qq, self.geom) for qq in q]
        return np.stack([p for p, _ in poses]), np.stack([R for _, R in poses])


# ── 재료 ───────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Material:
    """CB-Geo `MohrCoulomb` 의 입력 키와 같은 뜻 (각도는 deg)."""
    density: float = I.MPM_DENSITY
    youngs_modulus: float = I.MPM_YOUNGS_PA
    poisson_ratio: float = I.MPM_POISSON
    friction: float = I.MPM_FRICTION_DEG
    dilation: float = I.MPM_DILATION_DEG
    cohesion: float = I.MPM_COHESION_PA
    tension_cutoff: float = I.MPM_TENSION_CUTOFF_PA

    @property
    def bulk(self) -> float:
        return self.youngs_modulus / (3 * (1 - 2 * self.poisson_ratio))

    @property
    def shear(self) -> float:
        return self.youngs_modulus / (2 * (1 + self.poisson_ratio))

    @property
    def lame(self) -> float:
        return self.bulk - 2 * self.shear / 3

    @property
    def p_wave_speed(self) -> float:
        return math.sqrt((self.bulk + 4 * self.shear / 3) / self.density)

    def validate(self) -> "Material":
        if not (self.density > 0 and self.youngs_modulus > 0 and 0 <= self.poisson_ratio < .5):
            raise ValueError(f'invalid elastic constants: {self}')
        if not (0 <= self.dilation <= self.friction < 90):
            raise ValueError('need 0 <= dilation <= friction < 90 deg')
        if self.cohesion < 0:
            raise ValueError('cohesion must be >= 0')
        if self.friction > 0 and self.tension_cutoff > self.apex + 1e-9:
            raise ValueError('tension cutoff above the Mohr-Coulomb apex c·cot(phi)')
        return self

    @property
    def apex(self) -> float:
        phi = math.radians(self.friction)
        return self.cohesion / math.tan(phi) if phi > 0 else math.inf


DRY_SAND = Material(density=I.MPM_DRY_DENSITY, cohesion=0., tension_cutoff=0.)   # 무점착 기준 (~11-01 기본값)
MOIST_SAND = Material(density=I.MPM_MOIST_DENSITY, cohesion=I.MPM_MOIST_COHESION_PA,
                      tension_cutoff=I.MPM_MOIST_TENSION_CUTOFF_PA)   # 축축한 모래 (11-02~03 기본값)

# 이름으로 고르는 흙 프리셋 (스크립트 --material · 텔레옵 GUI 버튼). 순서 = 건조 → 중간 → 축축.
MATERIALS = {"dry": DRY_SAND, "default": Material(), "moist": MOIST_SAND}
MATERIAL_LABELS = {"dry": "건조 모래", "default": "중간 (기본)", "moist": "축축한 모래"}


def material_from_name(name: str | None) -> Material:
    """'dry' | 'default' | 'moist' (None = 'default') → Material."""
    key = name or "default"
    if key not in MATERIALS:
        raise ValueError(f"unknown soil material {name!r}; choose one of {tuple(MATERIALS)}")
    return MATERIALS[key]


def material_summary(m: Material) -> str:
    """패널·로그용 한 줄: ρ · c · 인장 · φ."""
    return (f"ρ {m.density:.0f} kg/m³ · c {m.cohesion / 1e3:g} kPa · "
            f"인장 {m.tension_cutoff / 1e3:g} kPa · φ {m.friction:g}°")


def stable_dt(material: Material, dx: float = I.MPM_DX_M, v_max: float = 0., cfl: float = I.MPM_CFL) -> float:
    """명시적 MPM 안정 시간 간격: dt ≤ CFL·dx / (c_p + |v|max)."""
    return cfl * dx / (material.p_wave_speed + max(0., v_max))


def substeps(material: Material, physics_dt: float = 1 / I.PHYSICS_HZ, dx: float = I.MPM_DX_M,
             v_max: float = 5., cfl: float = I.MPM_CFL) -> int:
    n = math.ceil(physics_dt / stable_dt(material, dx, v_max, cfl))
    if n > I.MPM_MAX_SUBSTEPS:
        raise ValueError(f'{n} MPM substeps per physics step exceeds MPM_MAX_SUBSTEPS={I.MPM_MAX_SUBSTEPS}'
                         ' (stiffer material or finer grid needs a larger budget)')
    return max(1, n)


# ── Mohr-Coulomb 되돌림 (주응력 공간) ──────────────────────────────────────────
def _mc_vectors(phi: float, psi: float):
    sp, ss = math.sin(phi), math.sin(psi)
    a = np.array([1 + sp, 0., sp - 1])          # 항복면 기울기  (σ1 ≥ σ2 ≥ σ3)
    b = np.array([1 + ss, 0., ss - 1])          # 소성 포텐셜 기울기 (비연합)
    a_ext, b_ext = np.array([0., 1 + sp, sp - 1]), np.array([0., 1 + ss, ss - 1])   # σ1 = σ2 모서리
    a_cmp, b_cmp = np.array([1 + sp, sp - 1, 0.]), np.array([1 + ss, ss - 1, 0.])   # σ2 = σ3 모서리
    return a, b, (a_ext, b_ext), (a_cmp, b_cmp)


def mc_yield(sig_sorted, material: Material) -> float:
    """f = (σ1 − σ3) + (σ1 + σ3) sin φ − 2c cos φ  (σ1 ≥ σ2 ≥ σ3, 인장 +). f ≤ 0 이면 탄성."""
    s1, _, s3 = sig_sorted
    phi = math.radians(material.friction)
    return (s1 - s3) + (s1 + s3) * math.sin(phi) - 2 * material.cohesion * math.cos(phi)


def mc_return_principal(sig, material: Material):
    """시행 주응력(내림차순) → (되돌린 주응력, 영역). 영역: 0 탄성, 1 평면, 2 모서리, 3 꼭짓점.

    Warp 커널 `soil_mpm.solver._mc_return` 이 같은 분기를 그대로 따른다.
    """
    sig = np.asarray(sig, float)
    phi, psi = math.radians(material.friction), math.radians(material.dilation)
    lam, G = material.lame, material.shear
    D = lam * np.ones((3, 3)) + 2 * G * np.eye(3)
    k = 2 * material.cohesion * math.cos(phi)
    apex = material.apex
    a, b, ext, cmp_ = _mc_vectors(phi, psi)
    out, zone = sig.copy(), 0
    f = a @ sig - k
    if f > 0:
        Db = D @ b
        r = sig - f / (a @ Db) * Db
        zone = 1
        if r[1] > r[0] + 1e-12 or r[2] > r[1] + 1e-12:
            a2, b2 = ext if r[1] > r[0] else cmp_
            Db2 = D @ b2
            A = np.array([[a @ Db, a @ Db2], [a2 @ Db, a2 @ Db2]])
            f2 = a2 @ sig - k
            dl = np.linalg.solve(A, [f, f2])
            r = sig - dl[0] * Db - dl[1] * Db2
            zone = 2
            if dl.min() < 0:
                zone = 3
        if zone != 3 and r.max() > apex + 1e-9 * max(1., abs(apex)):
            zone = 3
        out = np.full(3, apex) if zone == 3 else r
    if np.isfinite(material.tension_cutoff):
        out = np.minimum(out, material.tension_cutoff)      # Rankine 인장 차단 (σ_t ≤ 꼭짓점)
    return out, zone


def mc_return(stress, material: Material) -> np.ndarray:
    """대칭 응력 텐서 (3,3) 를 Mohr-Coulomb 항복면 안으로 되돌린다."""
    w, Q = np.linalg.eigh(np.asarray(stress, float))
    order = np.argsort(w)[::-1]
    w, Q = w[order], Q[:, order]
    r, _ = mc_return_principal(w, material)
    return (Q * r) @ Q.T


# ── 더미·판정 ──────────────────────────────────────────────────────────────────
def particle_spacing(dx: float = I.MPM_DX_M, ppc: int = I.MPM_PPC_1D) -> float:
    return dx / ppc


def sample_cone(center_xy, radius: float = I.MPM_PILE_RADIUS_M, height: float = I.MPM_PILE_HEIGHT_M,
                spacing: float | None = None, seed: int = 0, jitter: float = .25):
    """원뿔 더미를 정규 격자 입자로 채운다 → (위치 [N,3], 입자 부피 m³).

    격자 셀 중심에 놓고 셀 크기의 ±jitter/2 만큼 흔든다(격자 정렬로 생기는 줄무늬 방지).
    """
    h = particle_spacing() if spacing is None else float(spacing)
    rng = np.random.default_rng(seed)
    n_r, n_z = int(math.ceil(radius / h)), int(math.ceil(height / h))
    g = (np.arange(-n_r, n_r) + .5) * h
    z = (np.arange(n_z) + .5) * h
    X, Y, Z = np.meshgrid(g, g, z, indexing='ij')
    r = np.hypot(X, Y)
    keep = Z <= height * (1 - r / radius)
    p = np.stack([X[keep], Y[keep], Z[keep]], 1)
    p += (rng.random(p.shape) - .5) * jitter * h
    p[:, 2] = np.maximum(p[:, 2], .25 * h)
    p[:, :2] += np.asarray(center_xy, float)[:2]
    return p, h ** 3


def box_sdf(points_local, center, rot, half):
    """OBB 부호거리 (안 −). points_local 은 OBB 를 정의한 프레임(여기선 bucket 프레임)의 좌표."""
    q = (np.asarray(points_local) - center) @ rot              # 패널 축 좌표
    d = np.abs(q) - half
    outside = np.linalg.norm(np.maximum(d, 0), axis=-1)
    return outside + np.minimum(d.max(-1), 0)


def bucket_sdf(points_world, pivot, R, panels=BUCKET_MPM_PANELS):
    """버킷 패널(기본: 흙이 보는 MPM 판)에 대한 최소 부호거리 (world 점)."""
    local = (np.asarray(points_world, float) - pivot) @ R
    c, rots, half = panel_arrays(panels)
    return np.min([box_sdf(local, c[j], rots[j], half[j]) for j in range(len(c))], axis=0)


def _inside_polygon(xz, poly):
    x, z = xz[:, 0], xz[:, 1]
    inside = np.zeros(len(xz), bool)
    for i in range(len(poly)):
        (x0, z0), (x1, z1) = poly[i], poly[(i + 1) % len(poly)]
        cross = ((z0 > z) != (z1 > z))
        xint = x0 + (z - z0) * (x1 - x0) / np.where(z1 == z0, 1e-12, z1 - z0)
        inside ^= cross & (x < xint)
    return inside


def bucket_pocket_polygon(heap: float = I.MPM_BUCKET_HEAP_M) -> np.ndarray:
    """버킷 프레임 (x, z) '안' 영역: 윗판(z = 0) 아래 윤곽 + 입구(x = 0 면) 밖으로 heap 만큼 쌓인 고봉.

    예전엔 입구를 뒤 윗날~날끝 현으로 봐 윗판 아래 삼각형(최대 0.76 m 두께)을 '밖'으로 셌다 — 보이는 버킷은 윗판이
    막혀 있고 입구가 앞이다(11-01 USD 시각 메시 대조)."""
    tip = BUCKET_PROFILE[-1]
    return np.vstack([BUCKET_PROFILE, [-heap, tip[1]], [-heap, 0.], [0., 0.]])


def in_bucket(points_world, pivot, R, heap: float = I.MPM_BUCKET_HEAP_M,
              half_width: float = I.MPM_BUCKET_IN_Y_M) -> np.ndarray:
    """버킷에 담긴 입자 마스크 (bucket 프레임 윤곽 + 고봉, |y| ≤ half_width)."""
    local = (np.asarray(points_world, float) - pivot) @ R
    return (np.abs(local[:, 1]) <= half_width) & _inside_polygon(local[:, [0, 2]], bucket_pocket_polygon(heap))


def in_drop_zone(points_world, center_xy=I.DROP_NOMINAL[:2], radius: float = I.BB_BOX_R_IN,
                 top: float = I.BB_BOX_WALL_TOP + .5) -> np.ndarray:
    p = np.asarray(points_world, float)
    return (np.hypot(p[:, 0] - center_xy[0], p[:, 1] - center_xy[1]) < radius) & (p[:, 2] < top)


def pile_shape(points_world, center_xy=I.PILE_NOMINAL[:2]) -> dict:
    """더미 모양: 높이(상위 0.5 % 입자 z), 95 % 입자 반경, 평균 경사(°, 높이/반경). 흙 모델 비교(MPM vs PhysX 입자)에 쓴다.
    꼭짓점이 아니라 분위수라 무너지지 않은 처음 원뿔(1.56 m)도 ≈ 1.25 m 다 — 처음 값과 비교한다."""
    p = np.asarray(points_world, float)
    r = np.hypot(p[:, 0] - center_xy[0], p[:, 1] - center_xy[1])
    top, r95 = float(np.percentile(p[:, 2], 99.5)), float(np.percentile(r, 95))
    return dict(top_z_m=top, r95_m=r95, slope_deg=float(np.degrees(np.arctan2(top, max(r95, 1e-6)))))


def scattered_mask(points_world, pivot=None, R=None, center_xy=I.PILE_NOMINAL[:2],
                   radius: float = I.SOIL_SCATTER_R_M) -> np.ndarray:
    """흩어진 흙: 처음 더미 중심에서 radius 밖이면서 드롭존·버킷 밖인 입자 (튄 흙·흘린 흙)."""
    p = np.asarray(points_world, float)
    m = (np.hypot(p[:, 0] - center_xy[0], p[:, 1] - center_xy[1]) > radius) & ~in_drop_zone(p)
    if pivot is not None:
        m &= ~in_bucket(p, pivot, R)
    return m


def surface_heightfield(points, lo, hi, res: float = I.MPM_SURFACE_RES_M, particle_h: float | None = None):
    """입자 → 흙 윗면 높이장 (셀별 최고 입자 + 반 간격). 빈 셀은 0 (지면). 렌더·LiDAR 용."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    shape = np.maximum(np.ceil((hi[:2] - lo[:2]) / res).astype(int), 1)
    h = np.zeros(shape)
    p = np.asarray(points, float)
    ij = np.floor((p[:, :2] - lo[:2]) / res).astype(int)
    ok = (ij >= 0).all(1) & (ij < shape).all(1)
    top = p[ok, 2] + .5 * (particle_spacing() if particle_h is None else particle_h)
    np.maximum.at(h, (ij[ok, 0], ij[ok, 1]), top)
    return h


def bucket_surface_points(spacing: float = .05, panels=BUCKET_MPM_PANELS) -> np.ndarray:
    """버킷 패널 표면 표본 (bucket 프레임). GNS 내보내기에서 '운동학 입자'로 쓴다."""
    out = []
    c, rots, half = panel_arrays(panels)
    for j in range(len(c)):
        for axis in range(3):
            o = [i for i in range(3) if i != axis]
            g = [np.linspace(-half[j][i], half[j][i], max(2, int(np.ceil(2 * half[j][i] / spacing)) + 1)) for i in o]
            A, B = np.meshgrid(*g, indexing='ij')
            for sign in (-1, 1):
                p = np.zeros((A.size, 3))
                p[:, axis] = sign * half[j][axis]
                p[:, o[0]], p[:, o[1]] = A.ravel(), B.ravel()
                out.append(p @ rots[j].T + c[j])
    return np.unique(np.round(np.vstack(out), 6), axis=0)


# ── 스크립트 굴착 사이클 (검증·시연용, 학습 정책 아님) ────────────────────────────
# 각 구간 = (이름, tip 목표 world xyz, 버킷 절대 피치 rad, 최소 시간 s). 피치는 K.bucket_pitch 기준
# (boom+stick+bucket). 입구 법선 (r, z) 은 피치 0.05 에서 (−0.81, 0.58) = cab 쪽을 보고 38° 위 —
# 백호처럼 날이 앞장서 끌며 퍼 담는다. 피치 0.6 은 입구가 거의 위(0.92)를 봐 버킷 바닥이 흙을 미는
# 불도저가 된다(MPM 실측: 0.2 m³ 만 담김, 2026-11-01). 1.1 = 입구가 위(운반).
# tip 높이 0.22: 피치 0.05 에서 버킷 최저점이 tip 기준점보다 0.16 낮다 → 지면 위 ≈ 6 cm.
CYCLE_TIP_SPEED = 0.8      # [SIM] m/s, 원통좌표 경로 속도 상한
CYCLE_PITCH_RATE = 0.5     # [SIM] rad/s
CYCLE_DUMP_S = 2.5         # [SIM] 버킷 펴기(하역) 시간
CYCLE_HOLD_S = 2.0         # [SIM] 운반·하역 뒤 정지 관찰 시간


def dig_cycle_segments(pile_xy=I.PILE_NOMINAL[:2], drop_xy=I.DROP_NOMINAL[:2], geom: K.ArmGeometry = K.GEOM_V1,
                       radius: float = I.MPM_PILE_RADIUS_M, height: float = I.MPM_PILE_HEIGHT_M,
                       cut_depth: float = I.MPM_CYCLE_CUT_DEPTH_M, cut_z: float = .22, dig_pitch: float = .05,
                       carry_pitch: float = 1.1, carry_z: float = 3.2):
    """파일 먼 쪽에서 내려 cab 쪽으로 끌고, 말아 올리고, 드롭존 위로 스윙하는 tip 경로점.

    끌기는 원뿔 표면에서 cut_depth 아래를 따라 한 겹을 벗긴다(먼 쪽 → 꼭대기 아래 → 가까운 쪽). tip 은 지면 위
    cut_z 아래로는 안 내려간다. 예전처럼 tip 높이를 고정해 꼭대기 밑을 통째로 밀면 큰 더미(1.56 m)·축축한 모래에서
    흙 저항이 구동 한계를 넘어 팔이 0.25~0.38 rad 처졌다(11-02 실측)."""
    axis = (geom.base_xyz + geom.p_cab)[:2]
    pile_xy, drop_xy = np.asarray(pile_xy, float), np.asarray(drop_xy, float)
    u = (pile_xy - axis) / np.linalg.norm(pile_xy - axis)
    # 먼 쪽은 팔 도달 한계(cab 축에서 r ≈ 6 m) 안쪽으로: 중심 4.47 m + 1.5 m.
    # 가까운 쪽: 피치 0.05 로는 tip 높이 0.22 에서 r ≥ 4.25 m 만 닿는다(IK 실측) → 끄는 동안 피치를
    # 0.05 → 0.40 으로 올린다(실기도 끌면서 버킷을 조금씩 만다). 0.40 이면 r ≥ 2.8 m.
    r_far, r_near = min(radius - .1, 1.5), min(radius - .6, 1.15)
    far, near = pile_xy + u * r_far, pile_xy - u * r_near

    def tip_z(r, lift=0., depth=cut_depth):
        # 피치가 오르면 버킷 최저점이 tip 기준점보다 더 내려간다(0.05: −0.16, 0.40: −0.31) → lift 만큼 올린다
        return max(cut_z, height * max(0., 1 - r / radius) - depth) + lift
    d = (drop_xy - axis) / np.linalg.norm(drop_xy - axis)
    rot = euler_rotation((0., carry_pitch, math.atan2(d[1], d[0])))
    over_box = np.r_[drop_xy, carry_z] + rot @ I.P_TIP_IN_BUCKET    # 피벗이 드롭존 중심 위
    z_near = tip_z(r_near, .15)
    top = max(1.8, height + .6)
    # 내리기는 표면 바로 아래(0.1 m)까지만 — 버킷 바닥으로 흙을 수직으로 찍으면 붐이 구동 한계에 걸려 처졌다.
    # 끌기 앞 구간에서 비스듬히 cut_depth 까지 파고든다.
    return [('approach', np.r_[far, top], dig_pitch, 1.0),
            ('lower', np.r_[far, tip_z(r_far, depth=.1)], dig_pitch, 1.0),
            ('drag', np.r_[pile_xy, tip_z(0., .07)], dig_pitch + .17, 1.0),
            ('drag', np.r_[near, z_near], dig_pitch + .35, 1.0),
            # 말면서 들어 올린다(피치 1.4). 피치 1.4 에선 버킷 최저점이 tip 기준점보다 0.68 m 낮다. 묻힌 채 제자리에서
            # 말면 붐이 구동 한계에 걸렸다 → 끝 높이를 표면 위로(최저점이 흙 위로 나오게).
            ('curl', np.r_[near, max(z_near + .40, height * max(0., 1 - r_near / radius) + .70)], 1.4, 1.0),
            ('lift', np.r_[near + u * .2, max(2.6, top)], carry_pitch, 1.0),
            ('carry_hold', np.r_[near + u * .2, max(2.6, top)], carry_pitch, CYCLE_HOLD_S),
            ('swing', over_box, carry_pitch, 1.0)]


def cycle_entry(q_now, Q, dt: float = 1 / I.PHYSICS_HZ, rate_max=I.BB_RATE_MAX, min_s: float = 2.0):
    """지금 관절 목표 q_now 에서 계획 Q [T,4] 의 첫 자세로 부드럽게(smoothstep) 이어 붙인 관절 목표열 [n + T, 4].

    cab 은 연속 회전이라(I.CAB_CONTINUOUS) q_now 가 몇 바퀴 돌아 있을 수 있다 → 계획 전체의 cab 을 2π 의 정수배만큼 옮겨
    q_now 에 가장 가까운 가지로 맞춘다(같은 자세). 안 맞추면 진입이 그 바퀴 수만큼 되감는다 — 한 바퀴에 2 s 진입이면
    4.7 rad/s (11-10 검토에서 찾음). 진입 시간은 관절별 속도 한계 안이 되게 늘린다(smoothstep 최고 속도 = 1.5·Δ/T)."""
    q_now, Q = np.asarray(q_now, float), np.array(Q, float)
    c = I.JOINT_NAMES.index('cab')
    Q[:, c] += 2 * math.pi * round((q_now[c] - Q[0, c]) / (2 * math.pi))
    delta = Q[0] - q_now
    T = max(min_s, float((1.5 * np.abs(delta) / np.maximum(np.asarray(rate_max, float), 1e-6)).max()))
    s = np.linspace(0, 1, max(2, int(math.ceil(T / dt)) + 1))[:, None]
    return np.vstack([q_now + delta * (3 * s ** 2 - 2 * s ** 3), Q])


def _cyl(p, axis):
    return np.array([np.hypot(*(p[:2] - axis)), math.atan2(p[1] - axis[1], p[0] - axis[0]), p[2]])


def dig_cycle_plan(dt: float = 1 / I.PHYSICS_HZ, geom: K.ArmGeometry = K.GEOM_V1, segments=None, **kw):
    """물리 주기 관절 목표열 → (phases [T] str, q [T,4]). 경로는 원통좌표 (r, θ, z)+피치 선형 보간
    (smoothstep 시간), 매 표본 IK. 끝에 버킷만 펴는 하역과 정지 관찰을 붙인다."""
    segs = segments or dig_cycle_segments(geom=geom, **kw)
    axis = (geom.base_xyz + geom.p_cab)[:2]
    q, err = K.inverse(segs[0][1], target_pitch=segs[0][2], geom=geom, iters=400)
    if err > 1e-3:
        raise ValueError(f'cycle start unreachable ({err:.3g} m)')
    phases, rows = [segs[0][0]], [q.copy()]
    for (_, p0, a0, _), (name, p1, a1, tmin) in zip(segs[:-1], segs[1:]):
        c0, c1 = _cyl(p0, axis), _cyl(p1, axis)
        dth = (c1[1] - c0[1] + math.pi) % (2 * math.pi) - math.pi
        arc = math.hypot(math.hypot(c1[0] - c0[0], c1[2] - c0[2]), dth * max(c0[0], c1[0]))
        T = max(tmin, 1.5 * arc / CYCLE_TIP_SPEED, 1.5 * abs(a1 - a0) / CYCLE_PITCH_RATE)
        n = max(1, int(round(T / dt)))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            r, th, z = c0[0] + s * (c1[0] - c0[0]), c0[1] + s * dth, c0[2] + s * (c1[2] - c0[2])
            tip = np.array([axis[0] + r * math.cos(th), axis[1] + r * math.sin(th), z])
            q, err = K.inverse(tip, q0=q, target_pitch=a0 + s * (a1 - a0), geom=geom, iters=60)
            if err > 5e-3:
                raise ValueError(f'{name}: IK residual {err:.3g} m at s={s:.2f}')
            phases.append(name)
            rows.append(q.copy())
    q_dump = q.copy()
    q_dump[2] = I.JLIM_LO[2] + .05
    n = int(round(CYCLE_DUMP_S / dt))
    for k in range(1, n + 1):
        s = k / n
        s = s * s * (3 - 2 * s)
        phases.append('dump')
        rows.append(q + s * (q_dump - q))
    for _ in range(int(round(CYCLE_HOLD_S / dt))):
        phases.append('dump_hold')
        rows.append(q_dump.copy())
    return np.array(phases), np.array(rows)
