"""흙 모델 비교표 — smoke_soil_mpm.py / smoke_soil_pbd.py 의 summary.json 들을 나란히 (Isaac 불필요).

    python tools/compare_soil.py runs/soil_compare/mpm_moist runs/soil_compare/pbd_c0 ...
    python tools/compare_soil.py runs/soil_compare/*  --md      # 마크다운 표
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROWS = (
    ("모델", lambda d: "PhysX PBD" if d.get("model") == "physx_pbd" else "MPM"),
    ("재료", lambda d: _material(d)),
    ("상태", lambda d: d.get("status")),
    ("처음 더미 높이 m (상위 0.5%)", lambda d: _get(d, "pile_initial", "top_z_m")),
    ("가라앉힌 더미 높이 m", lambda d: _get(d, "pile_after_settle", "top_z_m")),
    ("가라앉힌 더미 경사 °", lambda d: _get(d, "pile_after_settle", "slope_deg")),
    ("퍼 담음 최대 m³", lambda d: d.get("scooped_peak_m3")),
    ("운반 시작 m³", lambda d: d.get("carry_start_m3")),
    ("운반 중 흘림", lambda d: d.get("carry_spill_fraction")),
    ("드롭존 kg", lambda d: d.get("delivered_kg")),
    ("붐 토크 실음/빔 kN·m", lambda d: _pair(d.get("boom_effort_loaded"), d.get("boom_effort_empty"))),
    ("흙 밖 추종 rad", lambda d: d.get("tracking_error_rad")),
    ("흙 속 처짐 rad", lambda d: d.get("dig_lag_rad")),
    ("흩어진 흙 (끝)", lambda d: d.get("scattered_fraction_end")),
    ("입자 속도 99.9% 최대 m/s", lambda d: d.get("particle_speed_p999_max")),
    ("실시간 배율", lambda d: d.get("realtime_factor")),
)


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _pair(a, b):
    if a is None or b is None:
        return None
    return f"{a / 1e3:.0f} / {b / 1e3:.0f}"


def _material(d):
    m = d.get("material") or {}
    if d.get("model") == "physx_pbd":
        kind = f"유체 · 점성 {m.get('viscosity')}" if m.get("fluid") else "알갱이"
        return (f"{kind} · μ {m.get('friction')} · cohesion {m.get('cohesion')} · adhesion {m.get('adhesion', 0)}"
                f"×{m.get('adhesion_scale', 1.0)} · ρ {m.get('density'):.0f}")
    if not m:
        return None
    return f"φ {m.get('friction'):.0f}° · c {m.get('cohesion', 0) / 1e3:g} kPa · ρ {m.get('density'):.0f}"


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.0f}"
    return str(v)


def table(dirs):
    data = []
    for d in dirs:
        f = Path(d) / "summary.json"
        if f.exists():
            data.append((Path(d).name, json.loads(f.read_text(encoding="utf-8"))))
    header = ["지표"] + [n for n, _ in data]
    body = [[label] + [_fmt(fn(s)) for _, s in data] for label, fn in ROWS]
    return header, body


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+")
    p.add_argument("--md", action="store_true")
    a = p.parse_args(argv)
    header, body = table(a.dirs)
    if a.md:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for r in body:
            print("| " + " | ".join(r) + " |")
    else:
        w = [max(len(str(r[i])) for r in [header] + body) for i in range(len(header))]
        for r in [header] + body:
            print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))


if __name__ == "__main__":
    main()
