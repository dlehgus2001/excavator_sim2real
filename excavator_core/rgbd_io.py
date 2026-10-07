"""
rgbd_io.py — RGB-D 데이터셋 인코딩 계약 (순수 파이썬 + numpy). RealSense D435if 방식.

**sim 과 실기가 depth 를 똑같이 저장·해독한다.** 실물 RealSense 는 depth 를
**16bit 정수, 단위 1 mm**(depth_scale=0.001 m)로 준다 — invalid 는 0. 우리 sim 저장도
이 규약을 따르면, 나중에 실물 D435if 데이터(pyrealsense2)를 코드 한 줄 안 바꾸고
같은 gridmap 에 넣을 수 있다. 이 파일이 그 **단일 규약**이다(isaac 무관, Jetson 동일).

디스크 레이아웃(harness/tools 가 이 규약으로 쓰고 읽는다):
  <session>/intrinsics.json          fx,fy,cx,cy,width,height,depth_scale_m,fov,model
           /frames.jsonl             프레임별: idx,t,cam_pos,cam_fwd/left/up,q(관절),파일명
           /color/NNNNNN.png         uint8 RGB
           /depth/NNNNNN.png         uint16, 단위 mm (RealSense 표준). 0=invalid

PNG 입출력 자체는 core 가 아니라 harness(sim, PIL 있음)·tools 가 한다 — core 는
numpy 만 쓴다(골든 룰). 여기는 **인코딩/디코딩 수학과 intrinsics** 만 정의한다.
실기 라이브 경로는 카메라가 이미 uint16 numpy 를 주므로 PNG 를 거치지 않는다.
"""

from __future__ import annotations

import json
import os

import numpy as np

from . import png_io
from .sensors import RgbdFrame

# RealSense 기본 depth 단위 = 1 mm. depth_m = raw_u16 * depth_scale_m.
RS_DEPTH_SCALE_M: float = 0.001


def encode_depth_mm(depth_m, scale: float = RS_DEPTH_SCALE_M) -> np.ndarray:
    """미터 depth → uint16 (단위 scale, 기본 mm). invalid(nan·0·음수)는 0. RealSense 규약."""
    d = np.asarray(depth_m, dtype=np.float64)
    valid = np.isfinite(d) & (d > 0)
    mm = np.where(valid, np.round(d / scale), 0.0)
    return np.clip(mm, 0, 65535).astype(np.uint16)


def decode_depth_mm(raw_u16, scale: float = RS_DEPTH_SCALE_M) -> np.ndarray:
    """uint16(mm) → 미터 depth float32. 0(invalid) → nan. encode 의 역."""
    raw = np.asarray(raw_u16)
    d = raw.astype(np.float32) * scale
    d[raw == 0] = np.nan
    return d


def intrinsics_from_fov(width: int, height: int,
                        hfov_deg: float, vfov_deg: float) -> dict:
    """FOV → 핀홀 intrinsics(dict). RealSense rs.intrinsics 와 같은 필드.

    실물은 캘리브값(cx,cy 가 중심에서 약간 벗어남 + 왜곡계수)을 쓴다. sim 은 이상적
    핀홀(cx=W/2, 왜곡 0). 소비자(gridmap)는 이 dict 만 보므로 sim/실기가 호환된다.
    """
    fx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    fy = (height / 2.0) / np.tan(np.radians(vfov_deg) / 2.0)
    return {
        "width": int(width), "height": int(height),
        "fx": float(fx), "fy": float(fy),
        "cx": float(width / 2.0), "cy": float(height / 2.0),
        "model": "pinhole", "coeffs": [0.0] * 5,
        "hfov_deg": float(hfov_deg), "vfov_deg": float(vfov_deg),
        "depth_scale_m": RS_DEPTH_SCALE_M,
    }


# ─────────────────────────────────────────────────────────────────────
#  데이터셋 읽기 — 저장한 세션(또는 실물 RealSense 덤프)을 되읽는다
# ─────────────────────────────────────────────────────────────────────
def load_intrinsics(session_dir: str) -> dict:
    with open(os.path.join(session_dir, "intrinsics.json"), encoding="utf-8") as f:
        return json.load(f)


def read_frame_index(session_dir: str) -> list[dict]:
    """frames.jsonl → 프레임 메타 리스트(idx, t, cam_pos, cam_fwd/left/up, q, 파일명)."""
    path = os.path.join(session_dir, "frames.jsonl")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_depth_m(session_dir: str, meta: dict, intr: dict) -> np.ndarray:
    """저장된 16bit depth PNG → 미터 depth(0→nan). 실물 RealSense 덤프도 동일."""
    u16 = png_io.read_png(os.path.join(session_dir, meta["depth"]))
    return decode_depth_mm(u16, float(intr.get("depth_scale_m", RS_DEPTH_SCALE_M)))


def load_rgbd_frame(session_dir: str, meta: dict, intr: dict) -> RgbdFrame:
    """세션의 한 프레임 → 계약 RgbdFrame (gridmap 이 바로 소비)."""
    depth = load_depth_m(session_dir, meta, intr)
    rgb = png_io.read_png(os.path.join(session_dir, meta["color"]))
    return RgbdFrame(rgb=rgb, depth=depth,
                     hfov_deg=float(intr["hfov_deg"]), vfov_deg=float(intr["vfov_deg"]),
                     t=float(meta.get("t", 0.0)))
