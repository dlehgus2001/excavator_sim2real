"""질량 성질(core mass_props) — Isaac 불필요."""
import numpy as np

from excavator_core import interface as I
from excavator_core.mass_props import (box_inertia, combine, principal, quat_to_matrix,
                                       shell_mass_properties)


def _cube_shell(a=2.0, c=(1.0, -2.0, 0.5)):
    v = np.array([[x, y, z] for x in (0, a) for y in (0, a) for z in (0, a)], float) + np.asarray(c) - a / 2
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = [(f[0], f[k], f[k + 1]) for f in faces for k in (1, 2)]
    return v, np.array(tris)


def test_shell_cube_matches_hollow_cube_formula():
    a, c = 2.0, (1.0, -2.0, 0.5)
    area, com, ipm = shell_mass_properties(*_cube_shell(a, c))
    assert np.isclose(area, 6 * a * a)
    assert np.allclose(com, c)
    assert np.allclose(ipm, np.eye(3) * 5 * a * a / 18)          # 속 빈 정육면체 I = 5 m a² / 18


def test_combine_point_masses_and_subtraction_roundtrip():
    box = (100.0, np.array([1.0, 0, 0]), box_inertia(100.0, (1, 2, 3)))
    cw = (50.0, np.array([-2.0, 0, 1.0]), box_inertia(50.0, (0.5, 2, 1)))
    m, c, Ic = combine([box, cw])
    assert np.isclose(m, 150.0)
    assert np.allclose(c, (100 * box[1] + 50 * cw[1]) / 150)
    m2, c2, I2 = combine([(m, c, Ic), (-cw[0], cw[1], -cw[2])])     # 다시 빼면 원래대로
    assert np.isclose(m2, 100.0) and np.allclose(c2, box[1]) and np.allclose(I2, box[2])


def test_principal_reconstructs_tensor():
    R = quat_to_matrix(np.array([0.9, 0.1, -0.3, 0.2]) / np.linalg.norm([0.9, 0.1, -0.3, 0.2]))
    I0 = R @ np.diag([3.0, 7.0, 9.0]) @ R.T
    d, q = principal(I0)
    Rq = quat_to_matrix(q)
    assert np.allclose(Rq @ np.diag(d) @ Rq.T, I0)
    assert np.isclose(np.linalg.det(Rq), 1.0) and q[0] >= 0


def test_mass_model_constants_are_plausible():
    assert I.MASS_MODEL in I.MASS_MODELS
    front = sum(I.ARM_LINK_MASS_KG.values())
    assert 2000.0 <= front <= 3200.0                             # 14 t 급 앞 작업장치 ≈ 2.5 t
    assert set(I.ARM_MESH_MASS_LINKS) <= set(I.ARM_LINK_MASS_KG)
    usd_total = 8000 + 3000 + 300 + 30 + 200 + 15 + 300 + 4 * 20   # USD 원본 (11-03 프로브)
    total = usd_total - (300 + 30 + 200 + 15 + 300) + front       # 카운터웨이트는 옮기기만 한다
    assert 13000.0 <= total <= 15000.0                           # 실기 운전 질량 14.1~14.6 t 근처
    assert 0 < I.COUNTERWEIGHT_KG < 8000 - 4 * I.WHEEL_MASS_KG
