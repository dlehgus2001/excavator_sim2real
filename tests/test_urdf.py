"""URDF 내보내기 (excavator_core.urdf) — 만든 URDF 가 core FK·관절 한계와 같은가. Isaac 불필요."""
from pathlib import Path

import numpy as np
import pytest

from excavator_core import interface as I, kinematics as K, urdf as U

ROOT = Path(__file__).resolve().parents[1]


def _qs(n=300, seed=0):
    return np.random.default_rng(seed).uniform(I.JLIM_LO_NOMINAL, I.JLIM_HI_NOMINAL, (n, 4))


@pytest.mark.parametrize("scale", [1.0, 1 / 14.5])
def test_urdf_fk_matches_core(scale):
    text = U.build_urdf(scale=scale)
    geom = K.geom_from_scene((0, 0, 0), scale=scale)
    for q in _qs():
        R, p = U.link_pose(text, q)
        assert np.abs(p - K.forward(q, geom)[0]).max() < 1e-6
        # 버킷 자세 = Rz(cab) · Ry(boom + stick + bucket)
        assert np.allclose(R, K._rz(q[3]) @ K._ry(q[0] + q[1] + q[2]), atol=1e-9)


def test_urdf_limits_follow_interface():
    j = U.parse_joints(U.build_urdf())
    assert j["cab_joint"]["type"] == "continuous" and j["cab_joint"]["lower"] is None
    for k, n in enumerate(I.JOINT_NAMES):
        d = j[f"{n}_joint"]
        assert d["effort"] == pytest.approx(I.arm_max_torque()[k], rel=1e-5)
        assert d["velocity"] == pytest.approx(I.arm_max_velocity()[k], rel=1e-5)
        if n != "cab":
            assert (d["lower"], d["upper"]) == pytest.approx(I.JOINT_LIMITS[n], abs=1e-5)
    old = U.parse_joints(U.build_urdf(limits=I.JOINT_LIMITS_USD))
    assert (old["stick_joint"]["lower"], old["stick_joint"]["upper"]) == pytest.approx(I.JOINT_LIMITS_USD["stick"], abs=1e-5)


def test_urdf_tree_matches_usd_names():
    j = U.parse_joints(U.build_urdf())
    assert {f"{n}_joint" for n in I.JOINT_NAMES} <= set(j)
    assert {f"{w}_joint" for w in I.WHEEL_LINKS} <= set(j)
    assert j["bucket_tip_joint"]["parent"] == "bucket"
    children = [d["child"] for d in j.values()]
    assert len(children) == len(set(children))          # 트리 (자식이 한 번씩)
    assert {d["parent"] for d in j.values()} - set(children) == {"base_link"}


def test_urdf_inertial_scaling():
    J = np.diag([1.0, 2.0, 3.0])
    s = 0.5
    import xml.etree.ElementTree as ET
    root = ET.fromstring(U.build_urdf(scale=s, inertials={"boom": (100.0, (1.0, 0.0, 2.0), J)}))
    ine = [l for l in root.iter("link") if l.get("name") == "boom"][0].find("inertial")
    assert float(ine.find("mass").get("value")) == pytest.approx(100 * s ** 3)
    assert float(ine.find("inertia").get("iyy")) == pytest.approx(2 * s ** 5)
    assert np.allclose(np.array(ine.find("origin").get("xyz").split(), float), [s, 0, 2 * s])


def test_real_urdf_matches_measurements_and_core():
    """실기 URDF: 핀 사이 거리 = 줄자 실측, FK = core geom_real, ASCII 만 (Jetson 파서용)."""
    text = U.build_real_urdf()
    assert text.isascii()
    j = U.parse_joints(text)
    assert np.linalg.norm(j["stick_joint"]["xyz"]) == pytest.approx(I.REAL_BOOM_LEN_M)
    assert np.linalg.norm(j["bucket_joint"]["xyz"]) == pytest.approx(I.REAL_STICK_LEN_M)
    assert np.linalg.norm(j["bucket_tip_joint"]["xyz"]) == pytest.approx(I.REAL_TIP_LEN_M)
    assert j["boom_joint"]["xyz"][0] == pytest.approx(I.REAL_SWING_TO_BOOM_PIN_X_M)   # 선회축 → 붐 핀 (앞 +)
    assert j["cab_joint"]["type"] == "continuous"
    geom = K.geom_real()
    for q in _qs():
        assert np.abs(U.link_pose(text, q)[1] - K.forward(q, geom)[0]).max() < 1e-9
    # 관절각 0: 링크 일직선·붐 수평 → 날끝 = 붐 핀 + 세 길이
    tip0 = K.forward(np.zeros(4), geom)[0]
    assert tip0 == pytest.approx(I.REAL_P_BOOM + [I.REAL_BOOM_LEN_M + I.REAL_STICK_LEN_M + I.REAL_TIP_LEN_M, 0, 0])


def test_exported_real_urdf_is_current():
    path = ROOT / "assets/urdf_real/excavator_real.urdf"
    if not path.exists():
        pytest.skip("assets/urdf_real/excavator_real.urdf 없음")
    assert path.read_text(encoding="utf-8") == U.build_real_urdf(), "tools/export_real_urdf.py 를 다시 실행"


def test_exported_urdf_is_current():
    """assets/urdf/excavator.urdf 가 있으면 interface 와 같은 운동학·한계여야 한다(바꾸면 export_urdf 다시 실행)."""
    path = ROOT / "assets/urdf/excavator.urdf"
    if not path.exists():
        pytest.skip("assets/urdf/excavator.urdf 없음")
    text = path.read_text(encoding="utf-8")
    got, want = U.parse_joints(text), U.parse_joints(U.build_urdf())
    assert set(got) == set(want)
    for n, d in want.items():
        assert np.allclose(got[n]["xyz"], d["xyz"], atol=1e-6), n
        for k in ("type", "parent", "child"):
            assert got[n][k] == d[k], (n, k)
        for k in ("lower", "upper", "effort", "velocity"):
            assert (got[n][k] is None) == (d[k] is None), (n, k)
            if d[k] is not None:
                assert got[n][k] == pytest.approx(d[k], rel=1e-5), (n, k)
    for m in ("base_link", "cab", "boom", "stick", "bucket"):
        assert (path.parent / "meshes" / f"{m}.stl").exists(), m
