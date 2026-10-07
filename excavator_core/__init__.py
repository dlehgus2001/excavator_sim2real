"""
excavator_core — 순수 파이썬 + numpy. Isaac 없이 돌고, Jetson 에서도 그대로 돈다.

골든 룰: 이 패키지는 isaacsim / isaaclab / omni 를 절대 import 하지 않는다.
        tests/test_core.py::test_no_isaac_imports 가 자동으로 검사한다.
"""

from . import interface, kinematics

__all__ = ["interface", "kinematics"]
