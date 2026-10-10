"""
soil.py — 버킷-토양 저항 surrogate (순수 파이썬 + numpy). track 2, RL plant 의 힘.

**노선 정합:** 굴착 *동작*은 데모(ep_0044)에서 유도하지만, 저항 *힘*은 데모에 없다
(kinematic 기록 + 유압 압력센서 부재). 힘을 데이터로 유도할 수 없으니 저항만은 구조적
prior 를 쓰고, 그 **파라미터를 실물 힘 로그에 맞춘다**(RESEARCH_LOG [33] 결정 ②). 동작은
데이터, 힘은 prior+보정 — 모순이 아니다.

두 후보를 **하나의 공통 인터페이스** 뒤에 둔다. 어느 쪽이(혹은 몇 개 파라미터가) 실물
힘을 설명하는지는 데이터가 답한다(CP 방식):

  FEEModel — Reece/McKyes 굴착저항 고전식(quasi-static, 스칼라 절삭력). 저렴·검증 가능.
             선례: IEEE *Adaptive Excavation Automation*(FEE+PPO, TERA/AGX) — 저항 18.1%↓.
             출처식: F/w = γd²Nγ + cdNc + QNQ + cₐdNca (McKyes/Reece, arXiv:2505.19330).
  RFTModel — 3D-RFT 요소적분(응력 ∝ depth, leading·submerged 면만). 3D 반력+lift 를 줘
             base 들썩임([32]④)까지 잇는다. 형태: Agarwal/Kamrin/Goldman 3D-RFT.
             ⚠️ 여기 커널은 **축소형**(법선/접선 이방성) — generic α Fourier 표가 자리에 꽂힌다.

공통 입력  ContactState : 우리가 가진 kinematic(자세·속도·깊이)만.  공통 출력 ResistanceWrench.
보정 seam : `fit_zeta_scale` 등이 실물 (state, 측정힘) 로그로 파라미터를 맞춘다.

isaacsim 을 import 하지 않는다(골든 룰). 같은 이 모델이 sim plant 와 (필요시) Jetson 에서 돈다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import interface as I


# ─────────────────────────────────────────────────────────────────────
#  파라미터 · 접촉 상태 · 반력 (공통 계약)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class SoilParams:
    """토양·접촉 파라미터. 기본값은 interface 의 문헌 seed — 전부 보정 대상."""
    density: float = I.SOIL_DENSITY_KG_M3      # kg/m³
    phi_deg: float = I.SOIL_PHI_DEG            # 내부마찰각
    delta_deg: float = I.SOIL_DELTA_DEG        # 토양-강재 마찰각
    cohesion: float = I.SOIL_COHESION_PA       # Pa
    adhesion: float = I.SOIL_ADHESION_PA       # Pa
    surcharge: float = I.SOIL_SURCHARGE_N_M    # N/m (날 앞 하중/폭)
    g: float = I.G_ACCEL
    # RFT 축소 커널
    rft_zeta: float = I.SOIL_RFT_ZETA_N_M3     # N/m³ (응력/깊이 스케일)
    rft_kn: float = I.SOIL_RFT_KN              # 법선 가중
    rft_kt: float = I.SOIL_RFT_KT              # 접선 가중

    @property
    def unit_weight(self) -> float:
        """γ = ρ·g  (N/m³)."""
        return self.density * self.g


@dataclass
class ContactState:
    """버킷 절삭날의 kinematic 접촉 상태 (world). 우리가 실제로 아는 것만 담는다.

    p     : 절삭날 기준점 world (m). FEE 깊이·RFT 요소 기준.
    v     : 그 점의 속도 world (m/s). 저항은 이 운동을 거스른다.
    R     : (3,3) 버킷 프레임 world, 열 = [x_len(안쪽), y_width(폭), z_normal(면법선)].
            RFT 요소 법선·배치에 쓴다. FEE rake 도 없으면 여기서 유도.
    omega : 버킷 각속도 world (rad/s). RFT 요소 속도 = v + ω×(r−p).
    rake  : FEE 날각(수평 대비, rad). None 이면 R 에서 유도.
    ground_z : 평지 지표 높이(m). 깊이 = ground_z − z.
    """
    p: np.ndarray
    v: np.ndarray
    R: np.ndarray = None
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))
    width: float = I.BUCKET_WIDTH_M
    blade_len: float = I.BUCKET_BLADE_LEN_M
    rake_rad: float = None
    ground_z: float = 0.0

    def __post_init__(self):
        self.p = np.asarray(self.p, float).reshape(3)
        self.v = np.asarray(self.v, float).reshape(3)
        self.omega = np.asarray(self.omega, float).reshape(3)
        if self.R is not None:
            self.R = np.asarray(self.R, float).reshape(3, 3)

    def depth(self) -> float:
        """기준점 관입 깊이(지표 아래 양수, 위는 0)."""
        return max(0.0, float(self.ground_z - self.p[2]))


@dataclass
class ResistanceWrench:
    """토양이 버킷에 가하는 반력. world 프레임, ref_point 기준 토크."""
    force: np.ndarray                          # (3,) N
    torque: np.ndarray                         # (3,) N·m (ref_point 둘레)
    ref_point: np.ndarray                      # (3,) 적용 기준점 world

    @staticmethod
    def zero(p) -> "ResistanceWrench":
        return ResistanceWrench(np.zeros(3), np.zeros(3), np.asarray(p, float).reshape(3))

    @property
    def magnitude(self) -> float:
        return float(np.linalg.norm(self.force))


def _horiz_unit(v):
    """속도의 수평 성분 단위벡터. 수평속도가 없으면 None."""
    vh = np.array([v[0], v[1], 0.0])
    n = np.linalg.norm(vh)
    return (vh / n) if n > 1e-9 else None


# ─────────────────────────────────────────────────────────────────────
#  FEE — Fundamental Equation of Earthmoving (Reece/McKyes)
#  F/w = γ d² Nγ + c d Nc + Q NQ + cₐ d Nca      (arXiv:2505.19330)
# ─────────────────────────────────────────────────────────────────────
def fee_n_factors(rake, phi, delta, beta, alpha=0.0):
    """무차원 N-계수 (rake ρ, φ, δ, 파괴각 β, 지표경사 α — 전부 rad).

    denom=sin(δ+ρ+φ+β) 가 특이(≤0)면 (nan,nan,nan,nan) 반환(호출부가 걸러냄).
    """
    denom = np.sin(delta + rake + phi + beta)
    if denom <= 1e-6:
        return (np.nan, np.nan, np.nan, np.nan)
    n_g = ((1.0 / np.tan(rake) + 1.0 / np.tan(beta))
           * np.sin(alpha + phi + beta)) / (2.0 * denom)
    n_c = np.cos(phi) / (np.sin(beta) * denom)
    n_q = np.sin(alpha + phi + beta) / denom
    n_ca = -np.cos(rake + phi + beta) / (np.sin(rake) * denom)
    return (n_g, n_c, n_q, n_ca)


def fee_failure_angle(rake, phi, delta, alpha=0.0, n=400):
    """파괴각 β* = argmin_β Nγ (무게항 최소, McKyes). 유효구간 격자탐색.

    닫힌형(평지) β=π/4−φ/2 를 기본 근방으로 두되, 특이점(δ+ρ+φ+β<π) 안에서 수치 최소화.
    """
    hi = np.pi - (delta + rake + phi) - 1e-3
    if hi <= 1e-3:                              # 유효 β 없음 → 평지 근사로 폴백
        return max(1e-3, np.pi / 4 - phi / 2)
    betas = np.linspace(1e-3, hi, n)
    ng = np.array([fee_n_factors(rake, phi, delta, b, alpha)[0] for b in betas])
    ok = np.isfinite(ng) & (ng > 0)
    if not ok.any():
        return max(1e-3, min(hi, np.pi / 4 - phi / 2))
    return float(betas[np.argmin(np.where(ok, ng, np.inf))])


def fee_force_per_width(depth, params: SoilParams, rake, alpha=0.0, surcharge=None):
    """FEE 절삭력/폭 (N/m) 과 파괴각 β. depth≤0 이면 0.

    F/w = γ d² Nγ + c d Nc + Q NQ + cₐ d Nca.  γ=단위중량, d=관입깊이.
    """
    if depth <= 0.0:
        return 0.0, 0.0
    phi = np.radians(params.phi_deg)
    delta = np.radians(params.delta_deg)
    Q = params.surcharge if surcharge is None else surcharge
    beta = fee_failure_angle(rake, phi, delta, alpha)
    n_g, n_c, n_q, n_ca = fee_n_factors(rake, phi, delta, beta, alpha)
    if not np.isfinite(n_g):
        return 0.0, beta
    f = (params.unit_weight * depth**2 * n_g
         + params.cohesion * depth * n_c
         + Q * n_q
         + params.adhesion * depth * n_ca)
    return float(max(0.0, f)), float(beta)


# ─────────────────────────────────────────────────────────────────────
#  RFT — 3D Resistive Force Theory (요소 적분, 축소 커널)
# ─────────────────────────────────────────────────────────────────────
def blade_elements(width, length, nx=6, ny=8):
    """평판 절삭면을 버킷-로컬 프레임에서 요소화. 반환 (centroids(M,3), area).

    로컬: x=안쪽(length), y=폭(width), 면은 x-y 평면, 바깥법선 = 로컬 +z.
    """
    xs = (np.arange(nx) + 0.5) / nx * length
    ys = (np.arange(ny) + 0.5) / ny * width - width / 2.0
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    cent = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    area = (width * length) / (nx * ny)
    return cent, float(area)


def rft_wrench(elem_pos, elem_nrm, elem_vel, area, ground_z, params: SoilParams,
               ref_point):
    """요소별 3D-RFT 축소 커널을 적분해 순 반력(world)을 낸다.

    각 leading·submerged 요소에 응력 σ = ζ·depth, 힘 방향은 운동을 거스른다:
      dF = −ζ·depth·area·( k_n·(v̂·n̂)₊·n̂ + k_t·v̂_tan )
    (n̂=바깥법선, v̂=요소 속도단위, v̂_tan=법선 제거한 접선단위). 지표 위/후퇴면은 0.
    ⚠️ 괄호 안 커널이 generic α(β,γ,ψ) 로 교체될 자리다(형태는 Agarwal 3D-RFT).
    """
    pos = np.asarray(elem_pos, float).reshape(-1, 3)
    nrm = np.asarray(elem_nrm, float).reshape(-1, 3)
    vel = np.asarray(elem_vel, float).reshape(-1, 3)
    nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
    depth = ground_z - pos[:, 2]
    vmag = np.linalg.norm(vel, axis=1)
    vhat = vel / (vmag[:, None] + 1e-12)
    vdotn = np.sum(vhat * nrm, axis=1)                 # >0 = 면이 매질로 전진(leading)
    active = (depth > 0) & (vmag > 1e-9) & (vdotn > 0)
    if not active.any():
        return ResistanceWrench.zero(ref_point)
    d = depth[active][:, None]
    n = nrm[active]
    vh = vhat[active]
    vdn = vdotn[active][:, None]
    vtan = vh - vdn * n
    vtan_hat = vtan / (np.linalg.norm(vtan, axis=1, keepdims=True) + 1e-12)
    sigma = params.rft_zeta * d * area                  # (k,1) 힘 크기 규모
    dF = -sigma * (params.rft_kn * vdn * n + params.rft_kt * vtan_hat)
    F = dF.sum(axis=0)
    r = pos[active] - np.asarray(ref_point, float).reshape(3)
    tau = np.cross(r, dF).sum(axis=0)
    return ResistanceWrench(F, tau, np.asarray(ref_point, float).reshape(3))


# ─────────────────────────────────────────────────────────────────────
#  공통 인터페이스 뒤의 두 모델
# ─────────────────────────────────────────────────────────────────────
@dataclass
class FEEModel:
    """Reece/McKyes FEE 스칼라 절삭력을 수평 운동 반대로 적용(1차 surrogate)."""
    params: SoilParams = field(default_factory=SoilParams)

    def wrench(self, st: ContactState) -> ResistanceWrench:
        d = st.depth()
        vh = _horiz_unit(st.v)
        if d <= 0.0 or vh is None:
            return ResistanceWrench.zero(st.p)
        rake = st.rake_rad if st.rake_rad is not None else _rake_from_R(st.R)
        f_per_w, _ = fee_force_per_width(d, self.params, rake)
        F = -(f_per_w * st.width) * vh                   # 수평 절삭 저항
        return ResistanceWrench(F, np.zeros(3), st.p.copy())


@dataclass
class RFTModel:
    """3D-RFT 요소적분. 임의 버킷 운동에 3D 반력+lift 를 준다."""
    params: SoilParams = field(default_factory=SoilParams)
    nx: int = 6
    ny: int = 8

    def wrench(self, st: ContactState) -> ResistanceWrench:
        R = st.R if st.R is not None else np.eye(3)
        cent, area = blade_elements(st.width, st.blade_len, self.nx, self.ny)
        pos = st.p[None, :] + cent @ R.T                 # 로컬→world
        nrm = np.broadcast_to(R[:, 2], pos.shape)        # 바깥법선 = 로컬 +z
        vel = st.v[None, :] + np.cross(st.omega[None, :], pos - st.p[None, :])
        return rft_wrench(pos, nrm, vel, area, st.ground_z, self.params, st.p)


def _rake_from_R(R):
    """버킷 프레임에서 FEE rake(면 법선이 수직에서 벗어난 각)를 유도. R 없으면 45°."""
    if R is None:
        return np.pi / 4
    nz = np.clip(abs(R[2, 2]), 0.0, 1.0)                 # 법선 z성분
    return float(np.arccos(nz))                          # 수평면(법선 수직)=0, 수직면=90°


# ─────────────────────────────────────────────────────────────────────
#  보정 seam — 실물 힘 로그로 파라미터를 맞춘다 (데이터가 답한다)
# ─────────────────────────────────────────────────────────────────────
def fit_zeta_scale(model, states, measured_forces) -> float:
    """측정 |F| 에 모델을 스칼라 배율로 최소제곱 정합 → 배율(실물 보정 1차 노브).

    실물 힘 데이터가 오기 전의 seam. 지금은 seed·구조 확정용, 값 검증은 실물 후.
    반환 s 를 params.rft_zeta(또는 밀도)에 곱하면 크기가 맞는다.
    """
    pred = np.array([model.wrench(s).magnitude for s in states])
    meas = np.asarray(measured_forces, float).ravel()
    num = float(np.dot(pred, meas))
    den = float(np.dot(pred, pred)) + 1e-12
    return num / den
