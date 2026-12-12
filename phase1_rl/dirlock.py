"""출력 폴더 배타 잠금 — torch 없이 (학습 CLI 가 상태 파일을 쓰기 전에 잡는다)."""
from __future__ import annotations

import os
from pathlib import Path


def _lock_dir(d: Path):
    """출력 폴더 배타 잠금 (프로세스가 끝나면 OS 가 푼다). 이미 다른 Trainer 가 쓰고 있으면 멈춘다."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    f = open(d / ".trainer.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise SystemExit(f"다른 학습이 이 출력 폴더를 쓰고 있다: {d} — 다른 --out 을 쓰거나 그 학습이 끝난 뒤에")
    return f
