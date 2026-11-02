"""GPU MPM 흙 (NVIDIA Warp). Isaac 에 의존하지 않는다 — Isaac Sim / Isaac Lab / 단독 파이썬 공용.

수식의 기준은 `excavator_core/soil_mpm.py` (numpy). 출처는 그 모듈 docstring (Kumar lab CB-Geo MPM).
"""
import os
import sys
import tempfile
from pathlib import Path


def use_ascii_temp():
    """NVRTC 는 비 ASCII 임시 경로(예: C:\\Users\\이도현\\AppData\\Local\\Temp)에 PCH 를 못 만든다
    ('invalid PCH directory', 2026-11-01 실측). 이 프로세스의 TEMP 와 Warp 커널 캐시만 ASCII 경로로
    돌린다 — 사용자 설정·다른 프로세스는 건드리지 않는다. warp 를 처음 쓰기 전에 불러야 한다."""
    if os.name != 'nt' or str(tempfile.gettempdir()).isascii():
        return None
    exe = Path(sys.executable).resolve()
    candidates = ([exe.parents[2] / 'kit/cache/excavator_mpm'] if len(exe.parents) > 2 else []) + \
        [Path(os.environ.get('PUBLIC', r'C:\Users\Public')) / 'excavator_mpm_cache']
    cache = next(p for p in candidates if str(p).isascii())
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['TEMP'] = os.environ['TMP'] = str(cache)
    tempfile.tempdir = str(cache)
    try:
        import warp
    except ImportError:          # numpy 만 쓰는 하위 모듈(gns_export)은 warp 없이도 된다
        return cache
    warp.config.kernel_cache_dir = str(cache / 'warp')
    return cache


use_ascii_temp()


def __getattr__(name):           # warp 가 필요한 것은 쓸 때 불러온다
    if name in ('MPMSoil', 'StepReport'):
        from . import solver
        return getattr(solver, name)
    raise AttributeError(name)
