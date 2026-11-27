"""
fit_bucket_linkage.py — 실기 버킷 4 절 링크 치수를 **Jetson 엔코더 보정식**(interface.REAL_HYD["bucket"]["calib_poly"])에 맞춘다.

가정: 버킷 엔코더 x 는 가이드(사이드) 링크가 암에 대해 도는 각(부호·영점은 모름 → s·각 + x0 로 같이 맞춘다).
4 절 = 암 위 가이드 축 S · 버킷 위 H 핀 E(버킷 좌표 E_b) · 둘이 만나는 핀 J (가이드 길이 a, H 링크 길이 b).
맞출 것: 유효 범위(q −8.6 ~ 90°)에서 x_모형(q) = x_보정식(q). 제약(벌점): 실측 관절 범위 −32 ~ 119° 전체에서 닫힘(토글에서
2 mm 여유), S 는 암 끝 안, J 는 암 몸통 밖(위), 링크 길이 2.5~7 cm.
11-21 (사용자 "관절이 버킷 안으로 들어간다 — PC490LC 참고"): H 핀은 **PC490 처럼 암–버킷 핀의 등 쪽** 윗판 위 브래킷에 —
핀 간격 3.3~4.1 cm(PC490 급 버킷 핀 중심 거리 533 mm ÷ 14.5 = 3.7 cm, 중고 매물 표기라 [추정]), 등 쪽(z ≥ 1.5 cm), 윗판에서
1.2 cm 이상 위. 그리고 real_design.linkage_clearance 의 모든 틈(만나는 핀·가이드·H 판·웹·로드 ↔ 보이는 버킷·브래킷·암) ≥ 2 mm.
(예전 FIT 은 H 핀이 입 쪽 1.6 cm 라 등 외곽이 핀을 감싼 버킷 속을 링크가 지났다.)
numpy 만 쓴다 (Nelder–Mead 를 직접). 결과는 interface.REAL_BUCKET_LINKAGE 형식으로 출력 — 손으로 옮긴다.
기본은 11-21 에 답이 나온 가지(side +1, 엔코더 부호 −1)만 시작점 4 개(수십 분). --all-branches 면 네 가지 모두 — 11-21 에
나머지 세 가지는 틈 제약을 못 지키고 RMS 1.9~6.9° 였다.

    python tools\\fit_bucket_linkage.py [--all-branches]
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from excavator_core import interface as I, real_shape as RS, real_design as RD  # noqa: E402
from excavator_core.hydraulics import BucketCalib  # noqa: E402

PIN = np.array([I.REAL_STICK_LEN_M, 0.0])
Q0 = I.REAL_BUCKET_LINKAGE["rest_bucket_q"]
CAL = BucketCalib()
Q_FIT = np.radians(np.linspace(CAL.q_lo, CAL.q_hi, 60))
Q_ALL = np.linspace(*I.REAL_JOINT_LIMITS["bucket"], 80)
Q_CLR = np.linspace(*I.REAL_JOINT_LIMITS["bucket"], 24)
CLEAR_M = 0.002
S_X_RANGE = (0.17, 0.23)                               # 가이드 축 x (암 좌표) — 버킷 핀 0.235 에서 0.5 ~ 6.5 cm 뒤
_TOP = np.asarray(I.REAL_DESIGN_GEOM["bucket_top"], float)
_TD = (_TOP[0] - _TOP[-1]) / np.linalg.norm(_TOP[0] - _TOP[-1])
_TN = np.array([_TD[1], -_TD[0]]) * (1 if np.array([_TD[1], -_TD[0]]) @ (np.array([0.1, 0.05]) - _TOP[-1]) > 0 else -1)


def plate_height(Eb):
    """H 핀이 윗판(버킷 속 반대쪽) 위로 얼마나 떠 있나 [m]."""
    return -float((np.asarray(Eb) - _TOP[-1]) @ _TN)
X_FIT = CAL.x_of_q(np.degrees(Q_FIT))
STICK = np.asarray(I.REAL_STICK_PROFILE, float)


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


_ROT = {}


def solve(p, side, qs):
    """p = [Sx, Sz, Ebx, Ebz, a, b] → J [n,2], L [n] (닫힘 여유용)."""
    S, Eb, a, b = p[:2], p[2:4], p[4], p[5]
    key = (len(qs), float(qs[0]), float(qs[-1]))
    if key not in _ROT:                                 # 관절각 표본은 고정 → 회전 행렬은 한 번만
        _ROT[key] = np.array([rot(-q) for q in qs])
    E = PIN + _ROT[key] @ Eb
    d = E - S
    L = np.linalg.norm(d, axis=1)
    Lc = np.clip(L, abs(a - b) + 1e-9, a + b - 1e-9)
    u = d / L[:, None]
    x = (a * a - b * b + Lc * Lc) / (2 * Lc)
    h = np.sqrt(np.maximum(a * a - x * x, 0))
    J = S + u * x[:, None] + np.c_[-u[:, 1], u[:, 0]] * side * h[:, None]
    return J, L, E


def cost(theta, side, sgn):
    p, x0 = theta[:6], theta[6]
    S, Eb, a, b = p[:2], p[2:4], p[4], p[5]
    J, _, _ = solve(p, side, Q_FIT)
    g = np.unwrap(np.arctan2(J[:, 1] - S[1], J[:, 0] - S[0]))
    x = sgn * np.degrees(g) + x0
    c = np.mean((x - X_FIT) ** 2)
    Ja, L, E = solve(p, side, Q_ALL)
    pen = np.sum(np.maximum(abs(a - b) + 0.002 - L, 0) ** 2 + np.maximum(L - (a + b) + 0.002, 0) ** 2) * 1e6
    pen += sum(np.maximum(lo - v, 0) ** 2 + np.maximum(v - hi, 0) ** 2 for v, lo, hi in (
        (S[0], *S_X_RANGE), (S[1], 0.0, 0.035), (a, 0.025, 0.07), (b, 0.025, 0.07),
        (np.linalg.norm(Eb), 0.033, 0.041), (Eb[1], 0.015, 0.06), (plate_height(Eb), 0.012, 0.05))) * 1e6
    clr = RD.linkage_clearance(Q_CLR, (S, Eb, a, b, side), n_seg=6)
    pen += sum(np.sum(np.maximum(CLEAR_M - v, 0) ** 2) for v in clr.values()) * 1e6
    pen += np.sum(RS._pip(Ja, STICK)) * 10.0          # J 가 암 몸통 안으로 들어가면
    ga = np.unwrap(np.arctan2(Ja[:, 1] - S[1], Ja[:, 0] - S[0]))
    pen += np.sum(np.maximum(-sgn * np.diff(ga), 0)) * 1e3          # 범위 전체에서 엔코더 단조
    return c + pen


def nelder_mead(f, x0, step, iters=1500):
    n = len(x0)
    pts = [x0] + [x0 + np.eye(n)[i] * step[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        o = np.argsort(vals); pts = [pts[i] for i in o]; vals = [vals[i] for i in o]
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1]); fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1]); fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c); fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0] + 0.5 * (p - pts[0]) for p in pts]; vals = [f(p) for p in pts]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def main():
    rng = np.random.default_rng(0)
    best = None
    step = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 20.0])
    branches = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] if "--all-branches" in sys.argv else [(1.0, -1.0)]
    for side, sgn in branches:
        for _ in range(4):
            ang = rng.uniform(np.radians(80), np.radians(115))            # 등 쪽 (z+), 약간 암 쪽
            th = np.r_[rng.uniform(0.18, 0.22), rng.uniform(0.005, 0.03), 0.037 * np.cos(ang), 0.037 * np.sin(ang),
                       rng.uniform(0.03, 0.06), rng.uniform(0.03, 0.06), rng.uniform(-200, 200)]
            th, v = nelder_mead(lambda t: cost(t, side, sgn), th, step)
            th, v = nelder_mead(lambda t: cost(t, side, sgn), th, step * 0.1)
            if best is None or v < best[0]:
                best = (v, th, side, sgn)
    v, th, side, sgn = best
    p = th[:6]
    J0, _, E0 = solve(p, side, np.array([Q0]))
    rms = np.sqrt(np.mean((sgn * np.degrees(np.unwrap(np.arctan2(*(solve(p, side, Q_FIT)[0] - p[:2]).T[::-1]))) + th[6]
                           - X_FIT) ** 2))
    print(f"비용 {v:.4g}  엔코더 RMS {rms:.3f} deg  side {side:+.0f} 부호 {sgn:+.0f}  x0 {th[6]:.2f}")
    print(f"a {p[4]:.4f}  b {p[5]:.4f}  E_b ({p[2]:.4f}, {p[3]:.4f}) |E_b| {np.linalg.norm(p[2:4]):.4f}  "
          f"윗판 위 {plate_height(p[2:4]):.4f}")
    clr = RD.linkage_clearance(Q_ALL, (p[:2], p[2:4], p[4], p[5], side))
    print("최소 틈 mm: " + ", ".join(f"{k} {v.min() * 1e3:.1f}" for k, v in clr.items()))
    print("REAL_BUCKET_LINKAGE = dict(guide_pivot_stick=({:.4f}, {:.4f}), h_pin_rest_stick=({:.4f}, {:.4f}), "
          "joint_rest_stick=({:.4f}, {:.4f}), rest_bucket_q={})".format(*p[:2], *E0[0], *J0[0], Q0))


if __name__ == "__main__":
    main()
