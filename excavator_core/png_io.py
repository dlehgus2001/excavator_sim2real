"""
png_io.py — 의존성 없는 최소 PNG 입출력 (numpy + 표준 zlib 만). 골든 룰 유지.

RGB-D 데이터셋을 **RealSense 표준 포맷**(16bit grayscale depth PNG, 8bit RGB color PNG)
으로 쓰고 읽는다. PIL 을 안 쓴다 — sim(Isaac 번들)과 Jetson 이 **같은 이 코덱**으로
데이터를 주고받아 파이프라인이 어긋나지 않는다. RealSense 가 만든 실물 PNG 도 읽는다
(필터 0~4 복원).

지원: color_type 0(grayscale, bit_depth 8/16), 2(RGB, 8). 우리가 쓸 때는 필터 0(None).
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

_SIG = b"\x89PNG\r\n\x1a\n"


def _chunk(typ: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + typ + data
            + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF))


def _write(path, arr: np.ndarray, bit_depth: int, color_type: int) -> None:
    arr = np.asarray(arr)
    h, w = arr.shape[:2]
    ch = {0: 1, 2: 3}[color_type]
    if bit_depth == 16:
        row = arr.astype(">u2").reshape(h, -1).tobytes()
    else:
        row = arr.astype(np.uint8).reshape(h, -1).tobytes()
    stride = w * ch * (bit_depth // 8)
    out = bytearray()
    for r in range(h):
        out.append(0)                                   # 필터 None
        out += row[r * stride:(r + 1) * stride]
    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(_SIG + _chunk(b"IHDR", ihdr)
                + _chunk(b"IDAT", zlib.compress(bytes(out), 6))
                + _chunk(b"IEND", b""))


def write_gray16(path, arr) -> None:
    """(H,W) uint16 → 16bit grayscale PNG (RealSense depth 표준)."""
    _write(path, np.asarray(arr).astype(np.uint16), 16, 0)


def write_gray8(path, arr) -> None:
    """(H,W) uint8 → 8bit grayscale PNG (시각화용)."""
    _write(path, np.asarray(arr).astype(np.uint8), 8, 0)


def write_rgb8(path, arr) -> None:
    """(H,W,3) uint8 → 8bit RGB PNG."""
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[2] >= 3:
        a = a[..., :3]
    _write(path, a.astype(np.uint8), 8, 2)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _unfilter(ft: int, line: bytearray, prev: bytes, bpp: int) -> None:
    if ft == 0:
        return
    for i in range(len(line)):
        a = line[i - bpp] if i >= bpp else 0
        b = prev[i]
        c = prev[i - bpp] if i >= bpp else 0
        x = line[i]
        if ft == 1:
            line[i] = (x + a) & 0xFF
        elif ft == 2:
            line[i] = (x + b) & 0xFF
        elif ft == 3:
            line[i] = (x + ((a + b) >> 1)) & 0xFF
        elif ft == 4:
            line[i] = (x + _paeth(a, b, c)) & 0xFF
        else:
            raise ValueError(f"알 수 없는 PNG 필터 {ft}")


def read_png(path) -> np.ndarray:
    """PNG → numpy. grayscale8/16 → (H,W), RGB8 → (H,W,3). 필터 0~4 복원."""
    data = open(path, "rb").read()
    if data[:8] != _SIG:
        raise ValueError("PNG 시그니처 아님")
    pos, idat = 8, bytearray()
    w = h = bd = ct = 0
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if interlace:
                raise ValueError("인터레이스 PNG 미지원")
        elif typ == b"IDAT":
            idat += chunk
        elif typ == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bps = bd // 8
    stride = w * ch * bps
    bpp = ch * bps
    recon = bytearray()
    prev = bytes(stride)
    off = 0
    for _ in range(h):
        ft = raw[off]; off += 1
        line = bytearray(raw[off:off + stride]); off += stride
        _unfilter(ft, line, prev, bpp)
        recon += line
        prev = bytes(line)
    dt = ">u2" if bd == 16 else np.uint8
    arr = np.frombuffer(bytes(recon), dtype=dt).astype(np.uint16 if bd == 16 else np.uint8)
    return arr.reshape(h, w) if ch == 1 else arr.reshape(h, w, ch)
