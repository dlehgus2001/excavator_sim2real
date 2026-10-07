"""
base_reaction_calc.py - ep_0044 에서 FEE/RFT 저항이 base 에 거는 반력 wrench 를 계산한다.
(순수 core, Isaac 불필요. sim 의 base_reaction_probe 가 재현해야 할 해석 기준값.)

버킷 tip 저항 F 는 기체(base)가 반력으로 받아야 한다:
  - 순 반력 = 저항력 F (팔을 타고 base 로 전달)
  - base 전복모멘트 = cross(tip - base_ground, F)
이 전복모멘트가 안정모멘트(무게 x 발자국 반폭)를 넘으면 전복. FEE(수평)는 대부분 yaw,
RFT(3D)는 실제 기울임 하중을 준다.

실행:  python tools/base_reaction_calc.py   (conda env exc_core)
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from excavator_core import interface as I
from excavator_core import kinematics as K
from excavator_core import soil as SOIL
from excavator_core.kinematics import _ry, _rz
from excavator_core.trajectory import load_reference

GROUND_Z = 0.9


def blade_rake(q, geom):
    chain = K.arm_joint_positions(q, geom)
    v = chain[4] - chain[3]
    n = np.linalg.norm(v) + 1e-9
    return float(np.clip(np.arcsin(np.clip(abs(v[2]) / n, 0, 1)),
                         np.radians(5), np.radians(85)))


def reactions(model_name):
    q_ref = load_reference()
    base = np.array([0.0, 0.0, I.BASE_Z_V1])
    base_ground = np.array([0.0, 0.0, 0.0])
    geom = K.geom_from_scene(base)
    params = SOIL.SoilParams()
    model = SOIL.FEEModel(params) if model_name == "fee" else SOIL.RFTModel(params)
    dt = 0.1
    prev = K.forward(q_ref[0][None], geom)[0]
    Fs, Ms = [], []
    for k in range(len(q_ref)):
        q = q_ref[k]
        tip = K.forward(q[None], geom)[0]
        vel = (tip - prev) / dt
        prev = tip
        if max(0.0, GROUND_Z - tip[2]) <= 0:
            Fs.append(np.zeros(3)); Ms.append(np.zeros(3)); continue
        rake = blade_rake(q, geom)
        if model_name == "fee":
            st = SOIL.ContactState(p=tip, v=vel, rake_rad=rake,
                                   width=I.BUCKET_WIDTH_M, ground_z=GROUND_Z)
        else:
            R = _rz(q[3]) @ _ry(q[0]) @ _ry(q[1]) @ _ry(q[2])
            st = SOIL.ContactState(p=tip, v=vel, R=R, omega=np.zeros(3), rake_rad=rake,
                                   width=I.BUCKET_WIDTH_M, blade_len=I.BUCKET_BLADE_LEN_M,
                                   ground_z=GROUND_Z)
        w = model.wrench(st)
        Fs.append(w.force)
        Ms.append(np.cross(tip - base_ground, w.force))
    return np.array(Fs), np.array(Ms)


def report(name):
    F, M = reactions(name)
    fmag = np.linalg.norm(F, axis=1); mmag = np.linalg.norm(M, axis=1)
    i, j = int(np.argmax(fmag)), int(np.argmax(mmag))
    print(f"== {name.upper()} -> base 반력 (ground_z={GROUND_Z}) ==")
    print(f"  순 반력 peak |F| = {fmag[i]:8.0f} N   @step {i}  vec={np.round(F[i],0)}")
    print(f"  전복모멘트 peak  = {mmag[j]:8.0f} N.m @step {j}  vec={np.round(M[j],0)}")
    # 전복모멘트의 수평성분(실제 기울임) vs 수직(yaw) 분해
    horiz = np.hypot(M[j][0], M[j][1]); yaw = abs(M[j][2])
    print(f"    -> 수평(기울임) {horiz:.0f} N.m,  수직(yaw) {yaw:.0f} N.m")


if __name__ == "__main__":
    report("fee")
    print()
    report("rft")
    print("\n전복 판정: 안정모멘트 = m_total*g*(발자국 반폭). 전복 = 전복모멘트 > 안정모멘트.")
    print("full-scale USD 무게 ~97 kN, RFT 전복모멘트 ~115 kN.m -> 반폭 >1.18 m 면 안정.")
    print("실기 1:14.5 (18~20 kg) 는 스케일이 달라 이 여유가 바뀐다 - 그 갭이 핵심.")
