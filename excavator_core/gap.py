"""
gap.py — sim-real gap 지표 (순수 파이썬 + numpy). 논문 평가축.

**sim(Isaac D435if·관절)과 실기(실물 D435if·엔코더)가 이 하나로 잰다.** isaacsim 을
import 하지 않는다(골든 룰). 같은 굴착 동작을 sim/실기에서 돌렸을 때 "얼마나 다른가"를
**관측 가능한 결과**로만 잰다 — 힘센서가 없으므로 온보드 센서가 보는 것만 쓴다.

평가축 (논문 범위: 보정+관측 gap)
  M1 지형 결과   depth→heightmap 의 굴착 전→후 변화. earthmoving 의 본질 결과.
                 grid_rmse(지형격자 차) · removed_volume(제거 m³).
  M2 기체 거동   관절각 궤적(엔코더) · base 기울임(IMU). trajectory_gap.
  M3 생산성      스쿱당 제거부피 m³. productivity_gap.

무릎(knee): 흙 모델 충실도 L0→L4 로 올릴 때 gap 이 어느 단계에서 더는 안 줄어드는가.
그 단계가 "충분한 최소 흙 모델" = 논문의 답. fidelity_knee 가 그 지수를 찾는다.

⚠️ 지표는 방향(sim vs real)에 무관한 거리다. 무엇이 참(real)인지는 호출자가 정한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gridmap import GridSpec


# ─────────────────────────────────────────────────────────────────────
#  M1  지형 결과 (heightmap)
# ─────────────────────────────────────────────────────────────────────
def grid_rmse(grid_a, grid_b) -> dict:
    """두 높이격자(같은 GridSpec)의 셀별 차이. 둘 다 유효(finite)한 셀에서만 잰다.

    원지형끼리든 변화격자(전−후)끼리든 그대로 쓴다 — sim heightmap vs real heightmap
    의 관측 gap 이 곧 이 값이다. 반환: rmse_m·mae_m·max_abs_m·n_valid.
    """
    a = np.asarray(grid_a, dtype=np.float64)
    b = np.asarray(grid_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"grid shape mismatch: {a.shape} vs {b.shape}")
    m = np.isfinite(a) & np.isfinite(b)
    n = int(m.sum())
    if n == 0:
        return {"rmse_m": float("nan"), "mae_m": float("nan"),
                "max_abs_m": float("nan"), "n_valid": 0}
    d = a[m] - b[m]
    return {"rmse_m": float(np.sqrt(np.mean(d * d))),
            "mae_m": float(np.mean(np.abs(d))),
            "max_abs_m": float(np.max(np.abs(d))),
            "n_valid": n}


def terrain_delta(before, after):
    """굴착 전→후 높이변화 격자 (before − after). 양수 = 걷어낸 높이.

    어느 한쪽이라도 결측(nan)인 셀은 nan. carve 는 흙을 되돌리지 않으므로 정상적으로
    음수 셀은 거의 없어야 한다(잡음·되메움 제외).
    """
    a = np.asarray(before, dtype=np.float64)
    b = np.asarray(after, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"grid shape mismatch: {a.shape} vs {b.shape}")
    d = a - b
    d[~(np.isfinite(a) & np.isfinite(b))] = np.nan
    return d


def removed_volume(before, after, spec: GridSpec) -> float:
    """굴착으로 낮아진 재료 부피 m³ = Σ max(before−after, 0)·셀면적.

    되메움(after>before)은 세지 않는다(굴착 생산성 지표라). 결측 셀은 제외.
    """
    d = terrain_delta(before, after)
    d = np.where(np.isfinite(d) & (d > 0.0), d, 0.0)
    return float(np.sum(d)) * (spec.res_m ** 2)


# ─────────────────────────────────────────────────────────────────────
#  M2  기체 거동 (관절 궤적 · base 기울임)
# ─────────────────────────────────────────────────────────────────────
def trajectory_gap(q_a, q_b) -> dict:
    """두 관절각 궤적 (T,D) 의 차이. 같은 명령을 sim/실기에서 돌린 실추종 비교.

    반환: rms_rad(전체) · max_rad · per_joint_rms (D,) · rms_deg. 시간축 길이가
    다르면 짧은 쪽에 맞춰 자른다(양쪽 같은 rate 가정 — 규약).
    """
    a = np.asarray(q_a, dtype=np.float64)
    b = np.asarray(q_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("q must be (T,D)")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"DOF mismatch: {a.shape[1]} vs {b.shape[1]}")
    t = min(a.shape[0], b.shape[0])
    d = a[:t] - b[:t]
    per_joint = np.sqrt(np.mean(d * d, axis=0))
    rms = float(np.sqrt(np.mean(d * d)))
    return {"rms_rad": rms,
            "rms_deg": float(np.degrees(rms)),
            "max_rad": float(np.max(np.abs(d))) if d.size else float("nan"),
            "per_joint_rms": per_joint,
            "n_steps": t}


def tilt_gap(tilt_a_rad: float, tilt_b_rad: float) -> dict:
    """base 기울임(IMU pitch/roll 크기) 차. 스케일 갭이 드러나는 축.

    반환: abs_rad · abs_deg. 단일 스칼라(peak 기울임) 비교용.
    """
    d = abs(float(tilt_a_rad) - float(tilt_b_rad))
    return {"abs_rad": d, "abs_deg": float(np.degrees(d))}


# ─────────────────────────────────────────────────────────────────────
#  M3  생산성 (스쿱당 제거 m³)
# ─────────────────────────────────────────────────────────────────────
def productivity_gap(vol_a_m3: float, vol_b_m3: float) -> dict:
    """스쿱당 제거부피 차. 반환: abs_m3 · rel (참=b 기준 상대오차).

    rel 은 b(참으로 두는 쪽)로 나눈다. b≈0 이면 rel=nan.
    """
    va, vb = float(vol_a_m3), float(vol_b_m3)
    d = abs(va - vb)
    rel = d / abs(vb) if abs(vb) > 1e-12 else float("nan")
    return {"abs_m3": d, "rel": rel}


# ─────────────────────────────────────────────────────────────────────
#  종합 + 무릎
# ─────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class SimRealGap:
    """한 충실도 단계에서의 sim-real gap (관측 3축)."""
    terrain_rmse_m: float      # M1
    volume_rel: float          # M3 (스쿱당 제거부피 상대오차)
    traj_rms_rad: float        # M2

    def scalar(self, w=(1.0, 1.0, 1.0)) -> float:
        """세 축을 가중합한 단일 gap 점수 — 무릎 곡선용. 기본 동일가중.

        축 단위가 달라 가중은 [TODO] 데이터로 정한다(정규화 스케일). 지금은 곡선
        모양(무릎 위치)만 보므로 상대비교로 충분하다.
        """
        return float(w[0] * self.terrain_rmse_m
                     + w[1] * self.volume_rel
                     + w[2] * self.traj_rms_rad)


def fidelity_knee(gaps, rel_tol: float = 0.1) -> int:
    """충실도 L0→L(n-1) 의 gap 수열에서 무릎 지수를 찾는다.

    무릎 = gap 이 **바닥에 사실상 도달한 가장 낮은 단계**. 즉 최소 gap 에서 전체 낙차의
    rel_tol 배 이내로 들어오는 첫 단계. "여기까지 올리면 충분, 그 위는 이득 없다" =
    충분한 최소 충실도. (한계개선을 쓰던 이전 정의는 낙차 *전*의 평평구간을 잘못 집었다 —
    FEE 만 넣고 carve 없으면 지형 결과가 안 변해 gap 이 안 줄어 L0 를 무릎으로 오판.)

    gaps: 대략 감소하는 수열(잡음 허용). 반환: 무릎 단계의 지수. 낙차가 없으면 0.
    """
    g = np.asarray(gaps, dtype=np.float64).ravel()
    if g.size <= 1:
        return int(g.size - 1) if g.size else -1
    gmin, gmax = float(np.min(g)), float(np.max(g))
    span = gmax - gmin
    if span <= 0:
        return 0                              # 전 단계 동일 → 낙차 없음
    thresh = gmin + rel_tol * span
    for i in range(g.size):
        if g[i] <= thresh:
            return i                          # 바닥권에 처음 든 단계 = 무릎
    return int(g.size - 1)
