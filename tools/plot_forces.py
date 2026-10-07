"""
plot_forces.py — dig_soil_visible 의 forces.jsonl 을 저항력-시간 곡선으로. (순수 stdlib)

굴착 중 버킷이 받는 흙 저항 |F| 를 시간축으로 그린다 — "굴착의 느낌"을 신호로 보여주는
슬라이드 ① 자료. 관입 깊이도 함께 얹어, 저항이 깊이를 따라 오르내리는 걸 보인다.
matplotlib 없이(exc_core 규칙) 테마 입힌 self-contained HTML 로 낸다. 브라우저로 열어
캡처하거나 그대로 첨부. 어떤 forces.jsonl 에도 다시 돌아간다.

    python tools/plot_forces.py                          # 최신 runs/rgbd/dig_*/forces.jsonl
    python tools/plot_forces.py runs/rgbd/dig_XXX/forces.jsonl
    python tools/plot_forces.py --out my_plot.html
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def latest_forces() -> str | None:
    cands = sorted(glob.glob(os.path.join("runs", "rgbd", "*", "forces.jsonl")))
    return cands[-1] if cands else None


def poly(points) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=None, help="forces.jsonl 경로")
    ap.add_argument("--out", default=None, help="출력 HTML(기본: 같은 폴더/forces_plot.html)")
    ap.add_argument("--zoom", action="store_true",
                    help="저항이 켜진 관입 국면만 확대(봉우리가 화면을 채운다). 슬라이드용.")
    args = ap.parse_args()

    path = args.path or latest_forces()
    if not path or not os.path.exists(path):
        print("  forces.jsonl 을 못 찾음. dig_soil_visible.py 를 먼저 실행하거나 경로를 지정.")
        return 1
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        print("  빈 로그."); return 1

    if args.zoom:                                            # 저항 켜진 구간 ±패딩만 남긴다
        act = [i for i, r in enumerate(rows) if r.get("soil_F", 0.0) > 1.0]
        if act:
            pad = max(6, (act[-1] - act[0]) // 4)
            lo, hi = max(0, act[0] - pad), min(len(rows), act[-1] + pad + 1)
            rows = rows[lo:hi]

    t = [r["t"] for r in rows]
    F = [r.get("soil_F", 0.0) / 1000.0 for r in rows]        # N -> kN
    D = [r.get("depth", 0.0) for r in rows]
    loop = [r.get("loop", 0) for r in rows]
    Tmin, Tmax = min(t), max(t)
    Tspan = (Tmax - Tmin) or 1.0
    Fmax = max(F) or 1.0
    Dmax = max(D) or 1.0
    Ftop = max(1.0, (int(Fmax) + 2))                          # y축 상단(kN) 여유
    peak_i = max(range(len(F)), key=lambda i: F[i])

    # 플롯 영역
    X0, X1, Y0, Y1 = 74, 940, 44, 300
    def sx(v): return X0 + ((v - Tmin) / Tspan) * (X1 - X0)
    def syF(v): return Y1 - (v / Ftop) * (Y1 - Y0)
    def syD(v): return Y1 - (v / (Dmax * 1.1)) * (Y1 - Y0)

    fpts = [(sx(t[i]), syF(F[i])) for i in range(len(t))]
    dpts = [(sx(t[i]), syD(D[i])) for i in range(len(t))]
    area = f"{X0:.1f},{Y1:.1f} " + poly(fpts) + f" {X1:.1f},{Y1:.1f}"

    # 스쿱(loop) 경계 시각
    bounds = []
    for i in range(1, len(loop)):
        if loop[i] != loop[i - 1]:
            bounds.append((loop[i], t[i]))
    # 스쿱 라벨 위치(각 loop 구간 중앙)
    seg_mid = {}
    for lp in sorted(set(loop)):
        ts = [t[i] for i in range(len(t)) if loop[i] == lp]
        seg_mid[lp] = (min(ts) + max(ts)) / 2

    # ── 자립형 SVG: 리터럴 색 + inline 속성 (CSS 변수·클래스 없음 → PPT 삽입 가능) ──
    CL = {"soil": "#A65A2E", "data": "#2C6E7F", "ink": "#22201C", "muted": "#726B5F",
          "line": "#DCD5C9", "grid": "#E7E0D4", "panel": "#FBF9F5", "paper": "#F3F0EA"}
    MONO = "ui-monospace, Consolas, 'Courier New', monospace"

    def T(x, y, s, sz, fill, anc="start", w="normal"):
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{MONO}" font-size="{sz}" '
                f'fill="{fill}" text-anchor="{anc}" font-weight="{w}">{s}</text>')

    # y축 눈금
    fticks = list(range(0, Ftop + 1, max(1, Ftop // 4)))
    gl = "".join(
        f'<line x1="{X0}" y1="{syF(v):.1f}" x2="{X1}" y2="{syF(v):.1f}" '
        f'stroke="{CL["grid"]}" stroke-width="1"/>' + T(X0 - 8, syF(v) + 4, v, 12, CL["muted"], "end")
        for v in fticks)
    # x축 눈금 — 표시 구간에 맞춘 간격
    import math
    step = max(0.2, round(Tspan / 6, 1))
    ticks, s = [], math.ceil(Tmin / step) * step
    while s <= Tmax + 1e-9:
        ticks.append(round(s, 1)); s += step
    xt = "".join(T(sx(s), Y1 + 22, f"{s:g}", 12, CL["muted"], "middle") for s in ticks)
    # 스쿱 구분선 + 라벨
    divs = "".join(
        f'<line x1="{sx(tt):.1f}" y1="{Y0}" x2="{sx(tt):.1f}" y2="{Y1}" '
        f'stroke="{CL["line"]}" stroke-width="1" stroke-dasharray="2 4"/>'
        for _, tt in bounds)
    slabs = "".join(T(sx(m), Y0 - 8, f"scoop {lp+1}", 12, CL["muted"], "middle")
                    for lp, m in seg_mid.items())

    px, py = sx(t[peak_i]), syF(F[peak_i])
    peak_lbl = (f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{CL["soil"]}" '
                f'stroke="{CL["panel"]}" stroke-width="2"/>'
                + T(px, py - 12, f"peak {F[peak_i]:.1f} kN", 12.5, CL["soil"], "middle", "700"))

    nscoop = len(set(loop))
    zoomed = args.zoom
    scoop_txt = "관입 국면 확대" if zoomed else f"스쿱 {nscoop}회"
    inner = f'''
      {gl}
      <line x1="{X0}" y1="{Y1}" x2="{X1}" y2="{Y1}" stroke="{CL["line"]}" stroke-width="1.2"/>
      {divs}{slabs}
      <polyline points="{poly(dpts)}" fill="none" stroke="{CL["data"]}"
        stroke-width="1.6" stroke-dasharray="5 4" opacity="0.85"/>
      <polygon points="{area}" fill="{CL["soil"]}" opacity="0.13"/>
      <polyline points="{poly(fpts)}" fill="none" stroke="{CL["soil"]}"
        stroke-width="2.2" stroke-linejoin="round"/>
      {peak_lbl}
      {xt}
      {T((X0+X1)/2, Y1+40, "timestep — time (s)", 12, CL["muted"], "middle")}
      {T(X0, 26, "soil resistance |F| (kN)", 12.5, CL["soil"], "start", "700")}
      {T(X1, 26, "bucket depth (m, dashed)", 12.5, CL["data"], "end", "700")}'''
    aria = f'aria-label="Soil resistance and bucket depth over timesteps during a dig ({scoop_txt})"'
    svg = f'<svg viewBox="0 0 1000 356" role="img" {aria}>{inner}</svg>'
    svg_file = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 356" '
                f'width="1000" height="356">'
                f'<rect width="1000" height="356" fill="{CL["paper"]}"/>{inner}</svg>')

    html = f'''<title>Soil resistance during a dig — the "feel" of digging</title>
<style>
  :root {{ --paper:#F3F0EA; --panel:#FBF9F5; --ink:#22201C; --muted:#726B5F;
    --line:#DCD5C9; --grid:#E7E0D4; --soil:#A65A2E; --data:#2C6E7F; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --paper:#191612; --panel:#221E18;
    --ink:#ECE6DC; --muted:#9A9083; --line:#39332A; --grid:#2C2820; --soil:#D2833F; --data:#54AABF; }} }}
  :root[data-theme="light"] {{ --paper:#F3F0EA; --panel:#FBF9F5; --ink:#22201C; --muted:#726B5F;
    --line:#DCD5C9; --grid:#E7E0D4; --soil:#A65A2E; --data:#2C6E7F; }}
  :root[data-theme="dark"] {{ --paper:#191612; --panel:#221E18; --ink:#ECE6DC; --muted:#9A9083;
    --line:#39332A; --grid:#2C2820; --soil:#D2833F; --data:#54AABF; }}
  * {{ box-sizing:border-box; }} body {{ margin:0; }}
  .wrap {{ --sans:ui-sans-serif,system-ui,"Segoe UI",sans-serif; --mono:ui-monospace,Consolas,monospace;
    background:var(--paper); color:var(--ink); font-family:var(--sans); min-height:100vh;
    padding:clamp(20px,5vw,56px) clamp(16px,4vw,44px); -webkit-font-smoothing:antialiased; }}
  .page {{ max-width:1000px; margin:0 auto; }}
  .eyebrow {{ font-family:var(--mono); font-size:12px; letter-spacing:.16em; text-transform:uppercase;
    color:var(--soil); margin:0 0 8px; }}
  h1 {{ font-size:clamp(21px,3vw,28px); font-weight:740; letter-spacing:-.015em; margin:0 0 8px; }}
  .lede {{ color:var(--muted); font-size:15px; max-width:70ch; margin:0 0 22px; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:14px;
    padding:clamp(14px,2.4vw,26px); box-shadow:0 10px 28px rgba(40,32,20,.06); }}
  .scroll {{ overflow-x:auto; }} svg {{ display:block; width:100%; height:auto; min-width:640px; }}
  .gl {{ stroke:var(--grid); stroke-width:1; }} .ax {{ stroke:var(--line); stroke-width:1.2; }}
  .div {{ stroke:var(--line); stroke-width:1; stroke-dasharray:2 4; }}
  .tl {{ font-family:var(--mono); font-size:12px; fill:var(--muted); font-variant-numeric:tabular-nums; }}
  .pk {{ font-family:var(--mono); font-size:12.5px; font-weight:700; fill:var(--soil); }}
  .cap {{ color:var(--muted); font-size:13.5px; margin-top:16px; max-width:76ch; }}
  .cap b {{ color:var(--ink); }}
  .legend {{ display:flex; gap:20px; flex-wrap:wrap; font-family:var(--mono); font-size:12.5px;
    color:var(--muted); margin-top:14px; }}
  .legend i {{ width:26px; height:0; border-top-width:3px; display:inline-block; vertical-align:middle; margin-right:7px; }}
</style>
<div class="wrap"><div class="page">
  <p class="eyebrow">excavator_v2 · slide ① soil resistance</p>
  <h1>Soil resistance during a dig — the "feel" of digging</h1>
  <p class="lede">엔진엔 흙 개념이 없어 버킷이 힘 없이 통과했다. FEE(고전 지반역학) 저항력을
  버킷에 넣자, 굴착 한 사이클 동안 팔이 실제로 <b>흙에 밀리는 힘</b>을 받는다 — 관입이 깊어지면
  저항이 커지고, 흙이 걷히면 잦아든다.</p>
  <div class="card">
    <div class="scroll">{svg}</div>
    <div class="legend">
      <span><i style="border-top:3px solid var(--soil)"></i>흙 저항 |F| (kN)</span>
      <span><i style="border-top:3px dashed var(--data)"></i>버킷 관입 깊이 (m)</span>
    </div>
    <p class="cap"><b>{scoop_txt}</b> — 버킷이 관입하며 저항이 <b>깊이를 따라 봉우리처럼 쌓였다
    풀린다</b>(깊이²에 비례하는 FEE 절삭력). <b>이 힘의 절대 크기는 지반 실내시험(γ·c·φ)으로
    보정</b>하면 실제에 정박한다 — 지금은 문헌 seed 라 곡선의 모양을 본다.</p>
  </div>
</div></div>'''

    out = args.out or os.path.join(os.path.dirname(path), "forces_plot.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    out_svg = os.path.splitext(out)[0] + ".svg"                # 자립형 SVG (PPT 삽입용)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(svg_file)
    print(f"  읽음: {path}  ({len(rows)}행, 스쿱 {len(set(loop))}회)")
    print(f"  저항 peak {F[peak_i]:.1f} kN @ t={t[peak_i]:.2f}s, 관입 깊이 max {Dmax:.2f} m")
    print(f"  저장(HTML): {out}   (브라우저로 열어 보기)")
    print(f"  저장(SVG) : {out_svg}   (PowerPoint 에 그림으로 직접 삽입)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
