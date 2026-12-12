"""1차 연구: 절토 2 계층 RL (Phase1_IsaacLab_RL_Spec.md). 설정 config.py · 알고리즘 ppo.py · MDP task.py · 흙 terrain.py."""
# Anaconda numpy(MKL) 와 pip torch 가 각자 OpenMP(libiomp5md.dll)를 싣는다. torch 가 먼저 올라오면 numpy 선형대수 첫 호출에서
# 'OMP: Error #15' 로 프로세스가 죽는다(12-09, 시스템 파이썬 3.14). numpy 쪽을 먼저 초기화하면 둘 다 정상 — torch 보다 먼저.
import numpy as _np

_np.linalg.inv(_np.eye(2))
