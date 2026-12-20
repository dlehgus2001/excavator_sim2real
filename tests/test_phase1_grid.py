"""1차 연구 RL 을 main-2 soil_grid 흙·WorksiteValves 로 (12-13, sim.soil_model "grid"). torch 만 쓰는 것은 늘 돌고,
soil_grid 흙(GridTerrain)은 warp 가 있는 파이썬(Isaac python.bat)에서만 돈다.
"""
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import phase1_rl  # noqa: E402,F401  (numpy OpenMP 를 torch 보다 먼저)

torch = pytest.importorskip("torch")

from excavator_core import hydraulics as H  # noqa: E402
from excavator_core import interface as I  # noqa: E402
from phase1_rl.config import Phase1Cfg, make_cfg  # noqa: E402
from phase1_rl.geometry import RealArm, matrix_to_quat_xyzw, quat_wxyz_to_matrix, rot_z, wrap  # noqa: E402
from phase1_rl.task import Phase1Env  # noqa: E402
from phase1_rl.valves import ValveBank  # noqa: E402


def test_worksite_valves_match_core():
    """ValveBank 'worksite' = core WorksiteValves (구간 나눈 지연 적분·버킷 엔코더 보정·두 단 선회·압력-유량·릴리프·선회 가속 토크
    한계). 같은 레버·관절·흙 토크로 매 step 목표·속도 목표가 같다 (목표는 매 step core 값으로 맞춰 오차가 쌓이지 않게)."""
    dt = 1.0 / I.PHYSICS_HZ
    rng = np.random.default_rng(0)
    q0 = np.array([-0.4, 1.6, 0.6, 0.3])
    for trial in range(4):
        core = H.WorksiteValves(q0.copy(), dt=dt, swing=True)
        bank = ValveBank(1, dt, "cpu", randomize=False, mode="worksite")
        bank.reset(torch.tensor([0]), torch.tensor(q0[None], dtype=torch.float32))
        q, lever = q0.copy(), np.zeros(4)
        for k in range(300):
            if k % int(rng.integers(3, 40)) == 0:
                lever = rng.choice([-1.0, -0.5, 0.0, 0.3, 1.0], 4)
            tau = rng.normal(0.0, 8.0, 4) if trial % 2 else np.zeros(4)
            bank.target[0] = torch.tensor(core.target, dtype=torch.float32)
            tc = core.step(lever, q, tau)
            spec = torch.tensor(np.array([[lever[3], lever[0], lever[1], lever[2]]]), dtype=torch.float32)
            tb, vb = bank.step(spec, torch.tensor(q[None], dtype=torch.float32), torch.tensor(tau[None], dtype=torch.float32))
            assert np.abs(tb[0].numpy() - tc).max() < 1e-4, (trial, k)
            assert np.abs(vb[0].numpy() - core.velocity).max() < 2e-3, (trial, k)
            q = q + 0.6 * (tc - q)


def test_quaternion_and_link_poses():
    """matrix_to_quat_xyzw 는 quat_wxyz_to_matrix 의 역 (모든 가지), link_poses 는 FK 핀·회전 그대로."""
    g = torch.Generator().manual_seed(0)
    q = torch.randn(256, 4, generator=g)
    q = q / q.norm(dim=-1, keepdim=True)
    R = quat_wxyz_to_matrix(q)
    back = quat_wxyz_to_matrix(matrix_to_quat_xyzw(R)[:, [3, 0, 1, 2]])
    assert (back - R).abs().max() < 1e-5
    arm = RealArm("cpu")
    qj = torch.tensor([[-0.5, 1.4, 0.8, 2.5], [0.2, 0.9, -0.3, -1.0]])
    fr = arm.fk(qj, torch.tensor([[0.1, -0.2, 0.003], [0.0, 0.0, 0.0]]), rot_z(torch.tensor([0.7, -2.9])))
    P = arm.link_poses(fr)
    assert P.shape == (2, 5, 7)
    for j, (pk, rk) in enumerate((("base_p", "base_R"), ("cab", "R_cab"), ("boom_pin", "R_boom"), ("stick_pin", "R_stick"),
                                  ("bucket_pin", "R_bucket"))):
        assert torch.allclose(P[:, j, :3], fr[pk].expand(2, 3), atol=1e-6)
        Rj = quat_wxyz_to_matrix(P[:, j, [6, 3, 4, 5]])
        assert torch.allclose(Rj, fr[rk].expand(2, 3, 3), atol=1e-5)


def test_wrench_torques_add_pure_torque_on_axes():
    arm = RealArm("cpu")
    fr = arm.fk(torch.tensor([[-0.5, 1.4, 0.8, 0.4]]))
    p, f = fr["tip"], torch.tensor([[3.0, -1.0, 7.0]])
    T = torch.tensor([[0.5, 2.0, -1.5]])
    tau = arm.wrench_torques(fr, p, f, T) - arm.joint_torques(fr, p, f)
    ay = fr["R_cab"][0, :, 1]
    assert torch.allclose(tau[0, :3], (T[0] * ay).sum().expand(3), atol=1e-6)
    assert abs(float(tau[0, 3]) - float(T[0, 2])) < 1e-6


def test_snapshot_keeps_design_surface():
    """스냅샷 → 되살리기에 목표면이 남는다 (12-13 전엔 0 으로 되살려 Step 3 재생·검증 지형이 학습 분포와 달랐다)."""
    cfg = make_cfg(overrides=["sim.num_envs=3", "sim.device=cpu", "terrain.grid_n=64", "terrain.high_obs_n=32",
                              "terrain.bucket_window=16", "sim.relax_window=24", "terrain.design_noise_m=[0.01,0.03]"])
    env = Phase1Env(cfg)
    t = env.terrain
    ids = torch.arange(3)
    t.generate_cut(ids)
    snap = t.snapshot(ids)
    d0 = t.design.clone()
    assert float(d0.abs().max()) > 0.005
    t.generate_cut(ids)
    t.restore(ids, snap)
    assert (t.design - d0).abs().max() < 2e-3                     # half 저장
    old = {k: v for k, v in snap.items() if k != "design"}         # 예전 스냅샷(목표면 없음)도 읽는다 → 0
    t.restore(ids, old)
    assert float(t.design.abs().max()) == 0.0


def test_soil_model_switch_and_checkpoint_compat():
    c = make_cfg(overrides=["sim.soil_model=grid"])
    assert abs(c.sim.physics_dt - 1.0 / I.PHYSICS_HZ) < 1e-12 and c.sim.decimation == 3
    assert abs(c.sim.control_dt - 0.05) < 1e-9
    assert c.terrain.grid_n == c.terrain.grid_n_soil and c.terrain.grid_n % c.terrain.high_obs_n == 0
    assert abs(c.terrain.extent_m - c.terrain.grid_n * I.REAL_SOIL_RES_M) < 1e-12
    old = Phase1Cfg().to_dict()
    old["sim"].pop("soil_model")
    assert Phase1Cfg.from_checkpoint(old).sim.soil_model == "height"          # 예전 체크포인트 = 예전 흙
    with pytest.raises(ValueError):
        make_cfg(overrides=["sim.soil_model=mpm"])


# ── soil_grid 흙 (warp 필요) ──
def _grid_env(n=2):
    pytest.importorskip("warp")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = make_cfg(overrides=[f"sim.num_envs={n}", f"sim.device={dev}", "sim.backend=torch", "sim.soil_model=grid"])
    return Phase1Env(cfg)


@pytest.mark.parametrize("soil_model", ["height", "grid"])
def test_cut_nominal_matches_training_mound(soil_model):
    """같은 물성·트럭 방위면 평가 기본 더미가 학습의 nominal 더미와 일치한다."""
    if soil_model == "grid":
        pytest.importorskip("warp")
    cfg = make_cfg(overrides=["sim.num_envs=2", "sim.device=cpu", "sim.backend=torch",
                              f"sim.soil_model={soil_model}", "terrain.nominal_prob=1", "terrain.soil_jitter=0"])
    cfg.terrain.soil_materials = ("default",)
    env = Phase1Env(cfg)
    t = env.terrain
    ids = torch.arange(2)
    t.generate_cut(ids, dump_az=torch.full((2,), math.pi / 4))
    h = t.h.clone()
    t.make_nominal_cut(ids)
    assert torch.allclose(t.h, h, atol=1e-6)
    assert not t.design.any()
    assert float(t.h.max()) == pytest.approx(0.10, abs=0.005)
    assert not t.h[:, torch.hypot(t.X, t.Y) < cfg.terrain.soil_clear_r_m - t.res].any()
    env.close()


@pytest.mark.parametrize("soil_model", ["height", "grid"])
def test_ik_carry_locks_only_until_open_over_bed(soil_model):
    """담긴 흙의 무게는 계속 작용하고 트럭 위에서 펴는 환경과 일반 조작만 쏟을 수 있다."""
    from phase1_rl.task import D_LIFT, D_OPEN, D_REACH, D_SWING, DUMP
    if soil_model == "grid":
        pytest.importorskip("warp")
    cfg = make_cfg(overrides=["sim.num_envs=7", "sim.device=cpu", "sim.backend=torch", f"sim.soil_model={soil_model}"])
    env = Phase1Env(cfg)
    ids, t = torch.arange(env.N), env.terrain
    env.valves.randomize = False
    env.mode = "hrl"
    t.make_nominal_cut(ids)
    env.reset_envs(ids, new_terrain=False)
    env.set_goal(ids, torch.zeros(env.N))
    q3, az, alpha = env._dump_pose(ids)
    q = torch.cat([q3, az[:, None]], dim=1)
    q[:, 2] = cfg.dump.open_pitch_rad + alpha - q[:, 0] - q[:, 1]
    q[3, 3] += math.pi / 2                # D_OPEN 이지만 실제 입구는 트럭 밖
    q[4, 2] += 0.5                        # 트럭 위지만 아직 펴는 중
    env.machine.reset(ids, q, t.yaw0)
    env.valves.reset(ids, q)
    env.phase[:6] = DUMP
    env.dphase[:6] = torch.tensor([D_LIFT, D_SWING, D_REACH, D_OPEN, D_OPEN, D_OPEN])
    t.load[:] = 1.10 * t.cap_struck
    start, ledger = t.load.clone(), t.ledger().clone()
    env.step(torch.zeros(env.N, 4))
    assert torch.equal(t.load[:5], start[:5])
    assert (t.load[5:] < start[5:]).all()
    assert (t.last["load_force"][:5, 2] < 0).all()
    assert torch.allclose(t.ledger(), ledger, atol=1e-7, rtol=0)
    env.reset_envs(ids[:1])
    assert not t.load_locked[0] and t.load_locked[1]
    env.close()


def test_grid_terrain_truck_bearing_by_yaw():
    """트럭은 soil_grid 에 고정(왼쪽 45°) — 무작위 트럭 방위 β(굴착기 좌표)는 차체 시작 yaw ψ = 트럭 방위 − β 로 낸다.
    더미는 선회축 0.35 m 밖, 트럭 자리(막힌 칸)는 흙 0, 장부는 깎기 전후 같다."""
    env = _grid_env(4)
    t = env.terrain
    beta = wrap(t.box_az - t.yaw0)
    lo, hi = (math.radians(a) for a in env.cfg.terrain.dump_az_abs_deg)
    assert bool(((beta.abs() >= lo - 1e-4) & (beta.abs() <= hi + 1e-4)).all())
    assert torch.allclose(env.machine.base_R[:, :2, 0], torch.stack([torch.cos(t.yaw0), torch.sin(t.yaw0)], -1), atol=1e-5)
    r = torch.hypot(t.X, t.Y)
    assert float((t.h * (r < 0.30)).abs().max()) < 1e-4                         # 굴착기 둘레는 맨땅
    assert float(t.h.masked_select(t.blocked).abs().max()) < 1e-6
    assert bool((t.V0 > 1e-4).all())


def test_grid_scripted_dig_and_dump():
    """teleop_real/benchmark_worksites 절토 키 순서로 기존 절토장(원뿔 7.4 L, 트럭 왼쪽 45°)을 한 번 떠서 트럭에 다 쏟는다
    (torch 몸체 — 관절이 목표를 따른다). 부피 장부(soil_grid invariant 와 같은 항)는 그대로."""
    env = _grid_env(2)
    t, mch = env.terrain, env.machine
    ids = torch.arange(2, device=env.device)
    # 이 조작열은 teleop_real 원본 작업장의 7.4 L 더미 기준이다. 학습용 cut_nominal 과 구분한다.
    t.soil.set(ids, I.REAL_SOIL_MATERIALS["default"])
    h = t.h0_full[t.crop].expand(2, -1, -1)
    t._write(ids, h, torch.zeros_like(h), torch.zeros_like(h), "cut", torch.zeros(2, device=env.device),
             t._material_rows(ids))
    assert float(t.yaw0.abs().max()) < 1e-6
    q0 = torch.tensor([-0.75, 1.6, 0.9, 0.0], device=env.device).expand(2, 4).clone()
    mch.reset(ids, q0, t.yaw0)
    env.valves.randomize = False
    env.valves.reset(ids, q0)
    env._tau.zero_()
    led0 = t.ledger().clone()
    peak = 0.0
    seq = [((0, 0, 0, 0), 1.0), ((0, -1, 0, 0), 2.5), ((1, 0, 0, 0), 1.0), ((0, 1, 0, 0), 2.63), ((0, 0, 1, 0), 1.5),
           ((-1, 0, 0, 0), 1.64), ((0, 0, 0, 0), .3), ((0, 0, 0, 1), .66), ((0, 0, 0, 0), 1.3), ((0, 0, -1, 0), 2.6),
           ((0, 0, 0, 0), 2.0)]
    for lev, sec in seq:                                                 # 레버 (boom, stick, bucket, swing) → 행동 (swing, boom, stick, bucket)
        a = torch.tensor([lev[3], lev[0], lev[1], lev[2]], dtype=torch.float32, device=env.device).expand(2, 4)
        for _ in range(round(sec * I.PHYSICS_HZ)):
            env._grid_physics_step(env.frames(), a)
            peak = max(peak, float(t.load.min()))
    t.sync()
    assert peak > 1.0e-3                                                  # 1 L 넘게 떴다
    assert float(t.load.max()) < 1e-5                                     # 다 쏟았다
    assert float(t.box_m3.min()) > 0.95 * peak                            # 트럭으로
    assert float((t.ledger() - led0).abs().max()) < 1e-7
    shipped = t.box_m3.clone()
    t.reset_truck(torch.ones(2, dtype=torch.bool, device=env.device))
    assert float(t.box_m3.abs().max()) < 1e-9 and torch.allclose(t.shipped_m3, shipped)
    assert float((t.ledger() - led0).abs().max()) < 1e-7


def test_grid_env_steps_and_snapshot_roundtrip():
    env = _grid_env(2)
    t = env.terrain
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        env.step((torch.rand(2, 4, generator=g) * 2 - 1).to(env.device))
    assert bool(torch.isfinite(t.h).all())
    ids = torch.arange(2, device=env.device)
    snap = t.snapshot(ids)
    h0, d0, yaw = t.h.clone(), t.design.clone(), t.yaw0.clone()
    t.generate_cut(ids)
    t.restore(ids, snap)
    assert (t.h - h0).abs().max() < 2e-3 and (t.design - d0).abs().max() < 2e-3
    assert torch.allclose(wrap(t.yaw0 - yaw), torch.zeros_like(yaw), atol=1e-5)


def test_replay_drops_snapshots_of_other_soil_model():
    """흙 모델을 바꿔 이어 갈 때 (예전 높이맵 128² ↔ soil_grid 192²) 섞인 Replay 가 sample 에서 터지지 않게 (12-13 검토)."""
    from phase1_rl.trainer import TerrainReplay, snap_key

    def snap(n, frame):
        s = {"h": torch.zeros(1, n, n), "design": torch.zeros(1, n, n), "E0": torch.zeros(1)}
        if frame:
            s["frame"] = frame
        return s
    r = TerrainReplay(8)
    for x in (snap(128, None), snap(192, "world"), snap(128, None), snap(192, "world")):
        r.add(x)
    assert r.keep_only(("world", (192, 192))) == 2 and len(r) == 2
    assert snap_key(r.sample(3)) == ("world", (192, 192))


def test_grid_generate_cut_dump_az_per_chunk(monkeypatch):
    """덤프 방위를 env 마다 주면 생성기 덩어리(_GEN_CHUNK)가 바뀌어도 제 행을 쓴다 (12-13 검토: 예전엔 늘 앞 행 반복)."""
    import phase1_rl.grid_soil as G
    env = _grid_env(4)
    monkeypatch.setattr(G, "_GEN_CHUNK", 2)
    t = env.terrain
    az = torch.tensor([-1.2, -0.4, 0.5, 1.3])
    t.generate_cut(torch.arange(4, device=t.device), az)
    beta = wrap(t.box_az - t.yaw0).cpu()
    assert torch.allclose(beta, az, atol=1e-4), beta


def test_eval_cut_terrain_matches_single_env_viewer():
    """검증 절토 지형 k = 시드 seed + k 로 env 하나씩 — view_phase1 --case k (env 하나) 와 같은 지형 (12-13 검토)."""
    from phase1_rl.evaluate import site_source
    cfg = make_cfg(overrides=["sim.num_envs=3", "sim.device=cpu", "sim.backend=torch"])
    env = Phase1Env(cfg)
    site_source(env, "cut", seed=77)(torch.arange(3))
    one = Phase1Env(make_cfg(overrides=["sim.num_envs=1", "sim.device=cpu", "sim.backend=torch"]))
    for k in range(3):
        g = one.terrain.gen
        one.terrain.gen = torch.Generator(device="cpu").manual_seed(77 + k)
        one.terrain.generate_cut(torch.tensor([0]))
        one.terrain.gen = g
        assert torch.allclose(env.terrain.h[k], one.terrain.h[0]), k


def _continue_check(env):
    t = env.terrain
    env.reset_all("low")
    ids = torch.tensor([0], device=env.device)
    h0 = t.h[0].clone()
    if env.grid:
        t._load[0] = 5e-4
    else:
        t.load[0] = 5e-4
    led0 = t.ledger()[0].item() if env.grid else None
    env.scoop_idx[0], env.stall[0] = 3, 1
    env.continue_terrain(ids)
    if env.grid:
        t.sync()
    assert torch.equal(t.h[0], h0)                                     # 지형 그대로
    assert float(t.load[0]) == 0.0 and abs(float(t.shipped_m3[0]) - 5e-4) < 1e-9   # 버킷 흙 = 실어 보냄
    assert int(env.scoop_idx[0]) == 3 and int(env.stall[0]) == 1      # 지형 계수기 그대로
    if led0 is not None:                                               # 부피 장부: 버킷 → 반출로 옮겼을 뿐
        assert abs(t.ledger()[0].item() - led0) < 1e-9


def test_continue_terrain_keeps_terrain_and_ships_bucket():
    """low_task.continue_terrain (12-13 사용자 — 첫 스쿱만 배운 하위가 낮아진·흐트러진 더미도 배우게): 같은 지형에서 다음 스쿱."""
    cfg = make_cfg(overrides=["sim.num_envs=2", "sim.device=cpu", "sim.backend=torch", "low_task.continue_terrain=1"])
    _continue_check(Phase1Env(cfg))


def test_continue_terrain_grid():
    _continue_check(_grid_env(2))


def _hold_resume_check(env):
    """검증 전후 학습 지형 들고 있다 되살리기 (12-13 사용자 — 검증마다 첫 스쿱으로 돌아가 이어 파기가 끊겼다)."""
    t = env.terrain
    env.reset_all("low")
    lo = torch.zeros(env.N, 4, device=env.device)
    for _ in range(30):                                                # 흙을 조금 바꿔 둔다
        env.step(lo + torch.tensor([0.0, 0.6, -0.6, 0.6], device=env.device))
    env.scoop_idx[:] = torch.arange(env.N, device=env.device) + 2
    h, E0, work = t.h.clone(), t.E0.clone(), t.work.clone()
    load = t.load.clone()
    led = t.ledger().clone() if env.grid else None
    ship = t.shipped_m3.clone()
    held = env.hold_low_state()
    t.generate_cut(torch.arange(env.N, device=env.device))            # 검증이 지형을 덮어쓴다
    env.reset_all("low")
    env.resume_low_state(held)
    assert torch.allclose(t.h, h) and torch.equal(t.E0, E0) and torch.equal(t.work, work)
    assert env.scoop_idx.tolist() == list(range(2, env.N + 2))
    assert torch.allclose(t.shipped_m3, ship + load) and float(t.load.abs().max()) == 0.0
    if led is not None:
        assert torch.allclose(t.ledger(), led, atol=1e-9)


def test_hold_resume_training_terrain():
    cfg = make_cfg(overrides=["sim.num_envs=2", "sim.device=cpu", "sim.backend=torch", "low_task.continue_terrain=1"])
    _hold_resume_check(Phase1Env(cfg))


def test_hold_resume_training_terrain_grid():
    _hold_resume_check(_grid_env(2))


def _snapshot_work_check(env):
    """12-15 검토: 스냅샷에 처음 작업 구역(work)이 없어 되살릴 때 남은 흙으로 다시 정했다 — 구역 밖으로 밀어낸 흙이 새 구역에
    들어가 구역 밖 흙·RMSE·평탄화 보상(같은 상태·같은 행동에 부호가 뒤집힘)이 바뀌었다 → work 를 저장해 그대로 되살린다.
    work 가 없는 예전 스냅샷이 섞이면 그 행만 지금 흙으로 다시 정한다."""
    from phase1_rl.trainer import _snap_cat
    t = env.terrain
    env.reset_all("low")
    r = torch.hypot(t.X, t.Y)
    out = (~t.work[0]) & (~t.blocked[0]) & (r > 0.40) & (r < 0.85)
    assert int(out.sum()) > 50
    h = t.h.clone()
    h[0] = torch.where(out, h[0] + 0.03, h[0])                       # 구역 밖으로 밀어낸 흙 (3 cm)
    snap0 = t.snapshot(torch.tensor([0]))
    snap0["h"] = h[0:1].half().cpu()
    t.restore(torch.tensor([0]), snap0)                                # 0 번 = 흙을 밀어낸 상태 (구역은 처음 것)
    work0, out0, rmse0 = t.work[0].clone(), float(t.outside_m3()[0]), float(t.rmse()[0])
    assert out0 > 1e-4
    snap = t.snapshot(torch.tensor([0]))
    old = {k: v for k, v in snap.items() if k != "work"}             # 예전 스냅샷 (work 없음)
    mixed = _snap_cat([snap, old])
    assert mixed["work_valid"].tolist() == [True, False]
    t.restore(torch.tensor([1, 0]), mixed)
    assert torch.equal(t.work[1], work0) and torch.equal(t.work[0], t.work[0])
    assert float(t.outside_m3()[1]) == pytest.approx(out0, rel=1e-3)
    assert float(t.rmse()[1]) == pytest.approx(rmse0, rel=1e-3)
    assert not torch.equal(t.work[0], work0)                         # 예전 행: 남은 흙으로 다시 정함 (밀어낸 흙이 구역 안)
    assert float(t.outside_m3()[0]) < 0.5 * out0
    env.close()


def test_snapshot_keeps_initial_work_zone():
    cfg = make_cfg(overrides=["sim.num_envs=2", "sim.device=cpu", "sim.backend=torch"])
    _snapshot_work_check(Phase1Env(cfg))


def test_snapshot_keeps_initial_work_zone_grid():
    _snapshot_work_check(_grid_env(2))
