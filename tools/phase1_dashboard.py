"""1차 연구 RL 학습 현황판 — 실시간 그래프 (표준 라이브러리만, Isaac·torch 불필요).

학습이 쓰는 `<out>/log.jsonl`·`run_status.json`·`config.json` 을 읽어 브라우저에 보여 준다. 학습과 따로 띄우고,
학습 중에도 끝난 뒤에도 쓸 수 있다 (파일만 읽는다 — 학습 폴더에 아무것도 쓰지 않는다).

    python tools/phase1_dashboard.py                      # runs/phase1 아래 학습 폴더들을 고를 수 있다
    python tools/phase1_dashboard.py --root runs/phase1 --port 8765
    → 브라우저에서 http://127.0.0.1:8765

화면은 3 초마다 새 줄만 가져와 그래프를 늘린다. 이 컴퓨터(127.0.0.1)에서만 열린다.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = pathlib.Path(__file__).resolve().parents[1]
HTML = pathlib.Path(__file__).with_name("phase1_dashboard.html")


def list_runs(root: pathlib.Path) -> list[dict]:
    out = []
    if root.is_dir():
        for d in root.iterdir():
            if d.is_dir() and ((d / "log.jsonl").exists() or (d / "run_status.json").exists()):
                f = d / "log.jsonl"
                out.append({"name": d.name, "mtime": (f if f.exists() else d).stat().st_mtime})
    return sorted(out, key=lambda r: -r["mtime"])


def read_json(f: pathlib.Path):
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_data(d: pathlib.Path, offset: int) -> dict:
    """offset 바이트 뒤의 완성된 줄만 (쓰는 중인 마지막 줄은 다음 번에). 파일이 줄었으면 처음부터 (reset)."""
    f = d / "log.jsonl"
    recs, reset, new_off = [], False, offset
    if f.exists():
        size = f.stat().st_size
        if size < offset:
            offset, reset = 0, True
        with open(f, "rb") as fh:
            fh.seek(offset)
            chunk = fh.read()
        end = chunk.rfind(b"\n")
        if end >= 0:
            for line in chunk[: end + 1].decode("utf-8", "replace").splitlines():
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except ValueError:
                        pass
            new_off = offset + end + 1
        else:
            new_off = offset
    cfg = read_json(d / "config.json") or {}
    sim, prot = cfg.get("sim", {}), cfg.get("protocol", {})
    info = {"backend": sim.get("backend"), "num_envs": sim.get("num_envs"),
            "low_success_rate": prot.get("low_success_rate"), "high_removal_target": prot.get("high_removal_target"),
            "low_follow_slope": prot.get("low_follow_slope"),
            "low_desired_kl": cfg.get("low_ppo", {}).get("desired_kl"),
            "high_desired_kl": cfg.get("high_ppo", {}).get("desired_kl"),
            "step1_max_iters": prot.get("step1_max_iters"), "step2_max_iters": prot.get("step2_max_iters"),
            "step3_rounds": prot.get("step3_rounds")}
    return {"records": recs, "offset": new_off, "reset": reset, "status": read_json(d / "run_status.json"),
            "config": info, "now": time.time()}


def make_handler(root: pathlib.Path):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):          # 콘솔 조용히
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                return self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/runs":
                return self._json({"root": str(root), "runs": list_runs(root)})
            if u.path == "/api/data":
                name = (q.get("run") or [""])[0]
                names = {r["name"] for r in list_runs(root)}
                if name not in names:                    # 목록에 있는 폴더 이름만 (경로 조작 막기)
                    return self._json({"error": f"학습 폴더가 없다: {name}"}, 404)
                try:
                    off = max(int((q.get("offset") or ["0"])[0]), 0)
                except ValueError:
                    off = 0
                return self._json(run_data(root / name, off))
            self._send(404, b"not found", "text/plain")
    return H


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=str(ROOT / "runs" / "phase1"), help="학습 폴더들(--out)이 있는 폴더")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    root = pathlib.Path(a.root).resolve()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(root))
    msg = f"학습 현황판: http://127.0.0.1:{a.port}  (학습 폴더 위치 {root}, 끄려면 Ctrl+C)"
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode(sys.stdout.encoding or "ascii", "replace").decode(sys.stdout.encoding or "ascii"), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
