"""Warp MPM 솔버 (soil_mpm.solver). warp 가 없으면 건너뛴다 — Isaac 파이썬에서 돌린다:

    C:\\isaacsim\\python.bat -m pytest tests/test_soil_mpm_warp.py -q
"""
import numpy as np
import pytest

wp = pytest.importorskip('warp')
import soil_mpm  # noqa: E402,F401  (ASCII temp)
from soil_mpm.solver import MPMSoil, mc_tensor_kernel  # noqa: E402
from excavator_core import interface as I, soil_mpm as S  # noqa: E402

DEVICE = 'cuda:0' if wp.is_cuda_available() else 'cpu'
SMALL = dict(lo=np.array([2.5, -4.5, 0.]), hi=np.array([5.5, -1.5, 2.5]), drop_zone=None, device=DEVICE)


def test_mc_kernel_matches_numpy_reference():
    m = S.DRY_SAND                                   # 커널 인자 k·apex·tcut = 0 (무점착)
    rng = np.random.default_rng(1)
    A = rng.normal(-1e4, 2e4, (500, 3, 3))
    A = (A + A.transpose(0, 2, 1)) / 2
    out = wp.zeros(len(A), dtype=wp.mat33, device=DEVICE)
    wp.launch(mc_tensor_kernel, dim=len(A), device=DEVICE,
              inputs=[wp.array(A.astype(np.float32), dtype=wp.mat33, device=DEVICE), out, m.lame, m.shear,
                      np.sin(np.radians(m.friction)), np.sin(np.radians(m.dilation)), 0., 0., 0.])
    ref = np.stack([S.mc_return(a, m) for a in A])
    assert np.abs(out.numpy() - ref).max() < 1e-4 * np.abs(A).max()


def test_gentle_pile_stays_put_and_steep_pile_flows():
    gentle, v = S.sample_cone((4., -3.), radius=1.0, height=.5, seed=1)      # 26.6° < φ 33°
    soil = MPMSoil(gentle, v, material=S.DRY_SAND, **SMALL)
    soil.settle(1.0)
    disp = np.linalg.norm(soil.positions()[0] - gentle, axis=1)
    assert np.isfinite(disp).all() and np.quantile(disp, .95) < .03
    steep, v = S.sample_cone((4., -3.), radius=.8, height=.8 * np.tan(np.radians(50.)), seed=1)
    soil = MPMSoil(steep, v, material=S.DRY_SAND, **SMALL)
    soil.settle(1.0)
    assert steep[:, 2].max() - soil.positions()[0][:, 2].max() > .1


def _column(h, w=.6):
    g = (np.arange(int(round(w / S.particle_spacing()))) + .5) * S.particle_spacing()
    z = (np.arange(int(round(h / S.particle_spacing()))) + .5) * S.particle_spacing()
    X, Y, Z = np.meshgrid(g - w / 2 + 4., g - w / 2 - 3., z, indexing='ij')
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)


def test_moist_column_stands_dry_column_collapses():
    """무지지 기둥: 축축한 모래(c 3 kPa)는 γH < q_u = 2c·tan(45°+φ/2) 이면 서고, 건조 모래는 무너진다."""
    m = S.MOIST_SAND
    h = .4
    assert m.density * I.G_ACCEL * h < 2 * m.cohesion * np.tan(np.radians(45 + m.friction / 2))
    pts = _column(h)
    top = {}
    for name, mat in (('moist', m), ('dry', S.DRY_SAND)):
        soil = MPMSoil(pts, S.particle_spacing() ** 3, material=mat, **SMALL)
        soil.settle(1.5)
        x = soil.positions()[0]
        assert np.isfinite(x).all()
        top[name] = np.quantile(x[:, 2], .98)
    assert top['moist'] > .85 * h, top
    assert top['dry'] < .7 * h, top


def test_set_material_switches_behavior_after_reset():
    """텔레옵 GUI 재료 버튼 경로: 축축한 모래로 만든 솔버를 set_material(건조) + reset 하면 건조 모래처럼 무너진다."""
    h = .4
    pts = _column(h)
    soil = MPMSoil(pts, S.particle_spacing() ** 3, material=S.MOIST_SAND, **SMALL)
    soil.set_material(S.DRY_SAND)
    soil.reset_envs([0], pts)
    assert soil.pmass == pytest.approx(S.DRY_SAND.density * soil.pvol0)
    soil.settle(1.5)
    assert np.quantile(soil.positions()[0][:, 2], .98) < .7 * h


def test_bucket_holding_soil_feels_its_weight():
    """정지한 버킷에 담긴 흙이 가라앉으면 버킷이 받는 힘 = 흙 무게 (운동량 보존 회계)."""
    piv, R = np.array([4., -3., 1.6]), S.euler_rotation((0., 1.0, 0.))       # 입구가 위
    # 버킷 안쪽 단면 가운데에 흙 덩어리
    g = (np.arange(8) + .5) * S.particle_spacing()
    X, Y, Z = np.meshgrid(g - .2, g - .2, g - .2, indexing='ij')
    local = np.stack([X.ravel() + .55, Y.ravel(), Z.ravel() - .75], 1)
    pts = local @ R.T + piv
    assert S.in_bucket(pts, piv, R).all()
    soil = MPMSoil(pts, S.particle_spacing() ** 3, **SMALL)
    soil.set_bucket(piv[None], R[None])
    fz = []
    for k in range(90):
        rep = soil.step(piv[None], R[None])
        if k >= 60:
            fz.append(rep.force[0, 2])
    weight = soil.mass_total * I.G_ACCEL
    assert S.in_bucket(soil.positions()[0], piv, R).mean() > .99
    assert -np.mean(fz) == pytest.approx(weight, rel=.10)


def test_reset_envs_is_independent():
    pts, v = S.sample_cone((4., -3.), radius=.6, height=.3, seed=2)
    soil = MPMSoil(pts, v, num_envs=2, **SMALL)
    soil.settle(.2)
    before = soil.positions()[1].copy()
    soil.reset_envs([0], pts + [0, 0, .1])
    x = soil.positions()
    assert np.allclose(x[0], pts + [0, 0, .1]) and np.allclose(x[1], before)


def _tray(a=.35, h=.45):
    """위가 열린 상자 (바닥 + 벽 넷, 삼각형 열 개, body 프레임) — 닫혀 있지 않은 메시."""
    v = np.array([[-a, -a, 0], [a, -a, 0], [a, a, 0], [-a, a, 0],
                  [-a, -a, h], [a, -a, h], [a, a, h], [-a, a, h]], float)
    f = [[0, 1, 2], [0, 2, 3]]
    for i in range(4):
        j = (i + 1) % 4
        f += [[i, j, j + 4], [i, j + 4, i + 4]]
    return v, np.array(f)


def test_mesh_body_holds_soil_and_feels_its_weight():
    """메시 껍질(열린 상자)이 흙을 담고, 받는 힘 = 흙 무게. 상자는 두 번째 body (버킷 패널은 멀리)."""
    g = (np.arange(8) + .5) * S.particle_spacing()
    X, Y, Z = np.meshgrid(g - .2, g - .2, g, indexing='ij')
    tray_at = np.array([4., -3., 1.0])
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel() + I.MPM_LINK_SHELL_M + .01], 1) + tray_at
    soil = MPMSoil(pts, S.particle_spacing() ** 3, panel_body=1, meshes=[(0, *_tray())], num_bodies=2,
                   primary_body=1, **SMALL)
    piv = np.array([[tray_at, [0., 0., -50.]]])                  # body 0 = 상자, body 1 = 버킷(도메인 밖)
    R = np.tile(np.eye(3), (1, 2, 1, 1))
    soil.set_bucket(piv, R)
    fz = []
    for k in range(90):
        rep = soil.step(piv, R)
        if k >= 60:
            fz.append(rep.body_force[0, 0, 2])
    x = soil.positions()[0]
    assert np.isfinite(x).all() and x[:, 2].min() > tray_at[2]           # 바닥을 뚫지 않았다
    assert -np.mean(fz) == pytest.approx(soil.mass_total * I.G_ACCEL, rel=.10)
    assert np.abs(rep.force).max() == 0                                 # 버킷(primary)은 아무것도 안 받는다


def test_moving_mesh_body_pushes_soil_and_feels_drag():
    """옆으로 움직이는 메시 벽이 흙 더미를 밀고, 그 반대 방향 힘을 받는다."""
    pts, v = S.sample_cone((4., -3.), radius=.6, height=.35, seed=3)
    wall_v = np.array([[-.05, -.6, 0.], [-.05, .6, 0.], [-.05, .6, .8], [-.05, -.6, .8]])   # x 를 향한 벽
    soil = MPMSoil(pts, v, meshes=[(0, wall_v, np.array([[0, 1, 2], [0, 2, 3]]))], panels=(), num_bodies=1, **SMALL)
    eye = np.eye(3)[None]
    soil.set_bucket(np.array([[3.0, -3., 0.]]), eye)                     # 벽은 더미 옆에서 기다린다
    soil.settle(.3)
    x0 = soil.positions()[0].copy()
    fx = []
    for k in range(1, 121):                                         # 0.6 m/s 로 2 s → 더미 한가운데까지
        p = np.array([[3.0 + .6 * k / 60, -3., 0.]])
        rep = soil.step(p, eye)
        fx.append(rep.body_force[0, 0, 0])
    x = soil.positions()[0]
    assert np.isfinite(x).all()
    assert (x[:, 0] - x0[:, 0]).mean() > .05                            # 흙이 +x 로 밀렸다
    assert x[:, 0].min() > 3.0 + 1.2 - .05 - I.MPM_LINK_SHELL_M - .03   # 벽을 빠져나간 흙이 없다
    assert np.mean(fx[60:]) < -100.                                     # 벽은 −x 로 저항을 받는다
